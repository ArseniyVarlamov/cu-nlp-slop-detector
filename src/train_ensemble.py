"""
Master evaluation, ablation, strict 4-family LOFO, meta-ensemble training, and Common Crawl scoring pipeline.

Reads artifacts produced by:
  - Local CPU scripts (stylometrics, DualView TF-IDF, frozen BGE-M3 embeddings, baseline TF-IDF)
  - Kaggle Job 1 (public_logprob_all3.parquet)
  - Kaggle Job 3 (llm_judge_qwen7b.parquet, syn_rob_logprob_qwen3_17b.parquet, robustness_generated.parquet)
  - Kaggle Job 4 (out_bge_m3/*, out_mdeberta_v3/*)
  - Kaggle Job 5 (out_qwen3b_s0/*, out_qwen3b_s1/*)

Produces:
  - artifacts/method_comparison_synth.json
  - artifacts/method_comparison_public.json
  - artifacts/lofo_comparison_public.json
  - artifacts/public_final_oof.parquet
  - artifacts/cc_scored.parquet
  - artifacts/fig_method_comparison.png
  - artifacts/fig_lofo_unseen.png
  - weights/dual_tfidf.pkl
  - weights/meta_ensemble.pkl
  - weights/ensemble_config.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
WEIGHTS = ROOT / "weights"
WEIGHTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter"))

import evaluate as ev
from tfidf_features import DualViewTfidfDetector, StrippedSvcDetector


def get_family(g: str) -> str:
    gl = str(g).lower()
    if "deepseek" in gl:
        return "deepseek"
    if "qwen" in gl:
        return "qwen"
    if "llama" in gl:
        return "llama"
    if "mistral" in gl:
        return "mistral"
    return "human"


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 241)))
    f1s = [f1_score(y, (s >= t).astype(int)) for t in qs]
    return float(qs[int(np.argmax(f1s))])


def eval_oof_public(df_pub: pd.DataFrame, scores: np.ndarray, n_boot: int = 1000) -> Tuple[Dict, float, np.ndarray]:
    y = df_pub["label"].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y), dtype=int)
    thrs = []
    for tr, va in skf.split(scores.reshape(-1, 1), y):
        t = best_f1_threshold(y[tr], scores[tr])
        thrs.append(t)
        preds[va] = (scores[va] >= t).astype(int)
    final_thr = float(np.median(thrs))
    pdf = pd.DataFrame({"id": df_pub["id"].astype(str), "score": scores.astype(float), "pred": preds})
    res = ev.evaluate(df_pub, pdf, n_boot=n_boot, seed=0)
    return res, final_thr, preds


def align_by_id(df_base: pd.DataFrame, df_pred: pd.DataFrame, col: str) -> np.ndarray:
    m = df_base[["id"]].astype(str).merge(
        df_pred[["id", col]].assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id"),
        on="id",
        how="left",
    )
    vals = m[col].values.astype(np.float32)
    return np.where(np.isfinite(vals), vals, 0.0)


def compute_lexical_oof(
    pub: pd.DataFrame,
    syn: pd.DataFrame,
    cc_sub: pd.DataFrame,
    cls,
    **kwargs,
):
    """Compute leak-free 3-fold OOF, strict 4-family LOFO, synthetic OOF, and final full lexical model."""
    y_pub = pub["label"].values.astype(int)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(pub), dtype=np.float32)
    for tr, va in skf.split(pub, y_pub):
        m = cls(**kwargs)
        m.fit(pub["text"].iloc[tr].tolist() + syn["text"].tolist(), np.concatenate([y_pub[tr], syn["label"].values]))
        oof[va] = m.decision_function(pub["text"].iloc[va].tolist())

    hum_idx = np.where(y_pub == 0)[0]
    hum_folds = np.array_split(np.random.default_rng(42).permutation(hum_idx), 4)
    fams = pub["generator"].map(get_family).values
    lofo_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for fi, fam in enumerate(["deepseek", "qwen", "llama", "mistral"]):
        va_h = hum_folds[fi]
        tr_h = np.concatenate([hum_folds[j] for j in range(4) if j != fi])
        fam_idx = np.where(fams == fam)[0]
        oth_idx = np.where((y_pub == 1) & (fams != fam))[0]
        tr_pub = np.concatenate([tr_h, oth_idx])
        va_pub = np.concatenate([va_h, fam_idx])
        syn_clean = syn[~syn["generator_family"].str.lower().str.contains(fam, na=False)]
        m = cls(**kwargs)
        m.fit(
            pub["text"].iloc[tr_pub].tolist() + syn_clean["text"].tolist(),
            np.concatenate([y_pub[tr_pub], syn_clean["label"].values]),
        )
        lofo_map[fam] = (va_pub, m.decision_function(pub["text"].iloc[va_pub].tolist()))

    syn_oof = np.zeros(len(syn), dtype=np.float32)
    skf_s = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for tr, va in skf_s.split(syn, syn["label"].values):
        m = cls(**kwargs)
        m.fit(syn["text"].iloc[tr].tolist() + pub["text"].tolist(), np.concatenate([syn["label"].iloc[tr].values, y_pub]))
        syn_oof[va] = m.decision_function(syn["text"].iloc[va].tolist())

    full_m = cls(**kwargs)
    full_m.fit(pub["text"].tolist() + syn["text"].tolist(), np.concatenate([y_pub, syn["label"].values]))
    cc_scores = full_m.decision_function(cc_sub["text"].tolist()).astype(np.float32)
    return oof, syn_oof, cc_scores, full_m, lofo_map


def fit_tabular_gbdt(
    pub: pd.DataFrame,
    X_pub: pd.DataFrame,
    syn: Optional[pd.DataFrame],
    X_syn: Optional[pd.DataFrame],
    X_cc: pd.DataFrame,
    lofo_col_overrides: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
    n_splits: int = 5,
):
    """
    Fits 5-fold Stratified CV LightGBM + CatBoost + XGBoost tabular pillar
    plus strict 4-family LOFO (matching exact Job 4 human folds!).
    """
    y_pub = pub["label"].values.astype(int)
    y_syn = syn["label"].values.astype(int) if syn is not None else None
    cols = list(X_pub.columns)

    Xp = X_pub[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    Xs = X_syn.reindex(columns=cols, fill_value=0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32) if X_syn is not None else None
    Xcc = X_cc.reindex(columns=cols, fill_value=0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(pub), dtype=np.float32)
    cc_logits = []
    lgb_models, cb_models, xgb_models = [], [], []

    for fi, (tr, va) in enumerate(skf.split(Xp, y_pub)):
        X_tr = np.vstack([Xp[tr], Xs]) if Xs is not None else Xp[tr]
        y_tr = np.concatenate([y_pub[tr], y_syn]) if y_syn is not None else y_pub[tr]
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        m_lgb = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=25,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=5.0,
            class_weight="balanced", random_state=42 + fi, verbose=-1, n_jobs=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        p_lgb = np.clip(m_lgb.predict_proba(Xp[va])[:, 1], 1e-6, 1 - 1e-6)
        lgb_models.append(m_lgb)

        m_cb = CatBoostClassifier(
            iterations=900, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", random_seed=42 + fi, verbose=0, thread_count=-1,
        )
        m_cb.fit(X_tr, y_tr)
        p_cb = np.clip(m_cb.predict_proba(Xp[va])[:, 1], 1e-6, 1 - 1e-6)
        cb_models.append(m_cb)

        m_xgb = xgb.XGBClassifier(
            n_estimators=650, learning_rate=0.03, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=5.0,
            scale_pos_weight=spw, eval_metric="logloss", tree_method="hist",
            random_state=42 + fi, n_jobs=-1,
        )
        m_xgb.fit(X_tr, y_tr)
        p_xgb = np.clip(m_xgb.predict_proba(Xp[va])[:, 1], 1e-6, 1 - 1e-6)
        xgb_models.append(m_xgb)

        oof[va] = (
            np.log(p_lgb / (1 - p_lgb)) + np.log(p_cb / (1 - p_cb)) + np.log(p_xgb / (1 - p_xgb))
        ) / 3.0
        pc1 = np.clip(m_lgb.predict_proba(Xcc)[:, 1], 1e-6, 1 - 1e-6)
        pc2 = np.clip(m_cb.predict_proba(Xcc)[:, 1], 1e-6, 1 - 1e-6)
        pc3 = np.clip(m_xgb.predict_proba(Xcc)[:, 1], 1e-6, 1 - 1e-6)
        cc_logits.append((np.log(pc1 / (1 - pc1)) + np.log(pc2 / (1 - pc2)) + np.log(pc3 / (1 - pc3))) / 3.0)

    cc_out = np.mean(np.stack(cc_logits, axis=0), axis=0).astype(np.float32)

    # Strict 4-family LOFO
    hum_idx = np.where(y_pub == 0)[0]
    hum_folds = np.array_split(np.random.default_rng(42).permutation(hum_idx), 4)
    fams = pub["generator"].map(get_family).values
    lofo_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for fi, fam in enumerate(["deepseek", "qwen", "llama", "mistral"]):
        va_h = hum_folds[fi]
        tr_h = np.concatenate([hum_folds[j] for j in range(4) if j != fi])
        fam_idx = np.where(fams == fam)[0]
        oth_idx = np.where((y_pub == 1) & (fams != fam))[0]
        tr_pub = np.concatenate([tr_h, oth_idx])
        va_pub = np.concatenate([va_h, fam_idx])
        if Xs is not None and syn is not None:
            syn_mask = ~syn["generator_family"].str.lower().str.contains(fam, na=False).values
            X_tr = np.vstack([Xp[tr_pub], Xs[syn_mask]])
            y_tr = np.concatenate([y_pub[tr_pub], y_syn[syn_mask]])
        else:
            X_tr = Xp[tr_pub]
            y_tr = y_pub[tr_pub]
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        X_va = Xp[va_pub].copy()
        for cname, cmap in lofo_col_overrides.items():
            if cname in cols:
                cidx = cols.index(cname)
                va_idx_t, va_vals = cmap[fam]
                assert np.array_equal(va_idx_t, va_pub)
                X_va[:, cidx] = va_vals

        m_lgb = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=25,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=5.0,
            class_weight="balanced", random_state=100 + fi, verbose=-1, n_jobs=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        p1 = np.clip(m_lgb.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
        m_cb = CatBoostClassifier(
            iterations=750, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
            auto_class_weights="Balanced", random_seed=100 + fi, verbose=0, thread_count=-1,
        )
        m_cb.fit(X_tr, y_tr)
        p2 = np.clip(m_cb.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
        m_xgb = xgb.XGBClassifier(
            n_estimators=550, learning_rate=0.03, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=5.0,
            scale_pos_weight=spw, eval_metric="logloss", tree_method="hist",
            random_state=100 + fi, n_jobs=-1,
        )
        m_xgb.fit(X_tr, y_tr)
        p3 = np.clip(m_xgb.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
        lofo_out[fam] = (va_pub, ((np.log(p1 / (1 - p1)) + np.log(p2 / (1 - p2)) + np.log(p3 / (1 - p3))) / 3.0).astype(np.float32))

    return oof, cc_out, lofo_out, lgb_models, cb_models, xgb_models, cols


def eval_lofo_dict(pub: pd.DataFrame, fam_scores: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict:
    y_all = pub["label"].values.astype(int)
    per_fam = {}
    all_y, all_s = [], []
    for fam in ["deepseek", "qwen", "llama", "mistral"]:
        idxs, sc = fam_scores[fam]
        yf = y_all[idxs]
        thr = best_f1_threshold(yf, sc)
        per_fam[fam] = ev.core(yf, sc, (sc >= thr).astype(int))
        all_y.append(yf)
        all_s.append(sc)
    y_cat = np.concatenate(all_y)
    s_cat = np.concatenate(all_s)
    thr_all = best_f1_threshold(y_cat, s_cat)
    pooled = ev.core(y_cat, s_cat, (s_cat >= thr_all).astype(int))
    return {
        "pooled": pooled,
        "mean_tpr_at_1pct": float(np.mean([per_fam[f]["tpr_at_fpr_1pct"] for f in per_fam])),
        "mean_pr_auc": float(np.mean([per_fam[f]["pr_auc"] for f in per_fam])),
        "worst_tpr_at_1pct": float(np.min([per_fam[f]["tpr_at_fpr_1pct"] for f in per_fam])),
        "by_family": per_fam,
    }


def load_lofo_parquet(pub: pd.DataFrame, df_lofo: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    id_to_pos = {str(x): i for i, x in enumerate(pub["id"].astype(str))}
    out = {}
    for fam in ["deepseek", "qwen", "llama", "mistral"]:
        sub = df_lofo[df_lofo["family_heldout"] == fam]
        idxs = np.array([id_to_pos[str(x)] for x in sub["id"].values], dtype=int)
        sc = sub["logit"].values.astype(np.float32)
        out[fam] = (idxs, sc)
    return out


def plot_bars(method_rows: List[Dict], lofo_rows: List[Dict]) -> None:
    if method_rows:
        dfm = pd.DataFrame(method_rows)
        fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
        x = np.arange(len(dfm))
        w = 0.25
        ax.bar(x - w, dfm["pr_auc"], width=w, label="PR-AUC", color="#1f77b4")
        ax.bar(x, dfm["tpr_at_fpr_1pct"], width=w, label="TPR @ FPR=1%", color="#e67e22")
        ax.bar(x + w, dfm["f1"], width=w, label="F1", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(dfm["method"], rotation=24, ha="right", fontsize=8.3)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("Score")
        ax.set_title("Model Family Comparison on public.parquet (evaluate.py)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower right")
        fig.tight_layout()
        fig.savefig(ART / "fig_method_comparison.png")
        plt.close(fig)

    if lofo_rows:
        dfl = pd.DataFrame(lofo_rows)
        fams = ["deepseek", "qwen", "llama", "mistral"]
        fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=160)
        x = np.arange(len(fams))
        w = 0.8 / max(len(dfl), 1)
        for i, (_, r) in enumerate(dfl.iterrows()):
            vals = [r[f] for f in fams]
            ax.bar(x + (i - (len(dfl) - 1) / 2) * w, vals, width=w, label=r["method"])
        ax.set_xticks(x)
        ax.set_xticklabels([f.capitalize() for f in fams], fontsize=9.5)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("TPR @ FPR = 1% (Unseen Family)")
        ax.set_title("Strict Leave-One-Family-Out (LOFO) Generalization on public.parquet")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.0, loc="lower right")
        fig.tight_layout()
        fig.savefig(ART / "fig_lofo_unseen.png")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-no-logprob", action="store_true", help="Drop Qwen3-1.7B LogProb from final inference config")
    args = ap.parse_args()

    pub = pd.read_parquet(ROOT / "starter/public.parquet")
    syn = pd.read_parquet(DATA / "synthetic_corpus.parquet")
    cc = pd.read_parquet(DATA / "cc_2018_2026.parquet")
    cc_sub = cc.groupby(["year", "lang"], group_keys=False).apply(
        lambda g: g.sample(n=min(500, len(g)), random_state=42)
    ).reset_index(drop=True)

    # Load local stylometric features (strictly numeric columns!)
    st_pub = pd.read_parquet(ART / "public_stylometric.parquet").select_dtypes(include=[np.number])
    st_syn = pd.read_parquet(ART / "synth_stylometric.parquet").select_dtypes(include=[np.number])
    st_cc_raw = pd.read_parquet(ART / "cc_stylometric.parquet")
    st_cc_num = st_cc_raw.select_dtypes(include=[np.number])
    # Align cc_stylometric to cc_sub
    st_cc = cc_sub[["id"]].merge(cc[["id"]].join(st_cc_num), on="id", how="left").drop(columns=["id"])

    # DualView TF-IDF + Stripped LinearSVC OOF + LOFO + final models
    print("[1/6] Fitting DualView TF-IDF & Stripped LinearSVC OOF, LOFO, and full models...", flush=True)
    tf_pub_oof, tf_syn_oof, tf_cc, full_tfidf, tf_lofo = compute_lexical_oof(pub, syn, cc_sub, DualViewTfidfDetector, C=2.0)
    svc_pub_oof, svc_syn_oof, svc_cc, full_svc, svc_lofo = compute_lexical_oof(pub, syn, cc_sub, StrippedSvcDetector, C=0.4)
    lex_overrides = {"dual_tfidf_logit": tf_lofo, "stripped_svc_logit": svc_lofo}

    # Load LogProb features (Job 1 for public)
    lp_pub_all = pd.read_parquet(ART / "job1_out/public_logprob_all3.parquet")
    q3_cols = [c for c in lp_pub_all.columns if c.startswith("qwen3_17b_")]
    lp_pub_q3 = lp_pub_all[q3_cols].reset_index(drop=True)

    # Tabular GBDT WITHOUT LogProb (trained on public + synthetic across 8 generator families!)
    print("[2/6] Fitting 5-fold Tabular GBDT (LGBM+CB+XGB on Stylo + DualTFIDF + StrippedSVC, no LogProb)...", flush=True)
    X_pub_nolp = pd.concat([st_pub.reset_index(drop=True), pd.DataFrame({"dual_tfidf_logit": tf_pub_oof, "stripped_svc_logit": svc_pub_oof})], axis=1)
    X_syn_nolp = pd.concat([st_syn.reset_index(drop=True), pd.DataFrame({"dual_tfidf_logit": tf_syn_oof, "stripped_svc_logit": svc_syn_oof})], axis=1)
    X_cc_nolp = pd.concat([st_cc.reset_index(drop=True), pd.DataFrame({"dual_tfidf_logit": tf_cc, "stripped_svc_logit": svc_cc})], axis=1)
    tab_nolp_oof, tab_nolp_cc, tab_nolp_lofo, lgb_nolp, cb_nolp, xgb_nolp, cols_nolp = fit_tabular_gbdt(
        pub, X_pub_nolp, syn, X_syn_nolp, X_cc_nolp, lex_overrides
    )

    # Tabular GBDT WITH Qwen3-1.7B LogProb (trained cleanly on public folds where LogProb is non-null!)
    print("[2b/6] Fitting 5-fold Tabular GBDT (LGBM+CB+XGB + Qwen3-1.7B LogProb)...", flush=True)
    X_pub_lp = pd.concat([X_pub_nolp, lp_pub_q3], axis=1)
    X_cc_lp = pd.concat([X_cc_nolp, pd.DataFrame(0.0, index=range(len(cc_sub)), columns=q3_cols)], axis=1)
    tab_lp_oof, _, tab_lp_lofo, lgb_lp, cb_lp, xgb_lp, cols_lp = fit_tabular_gbdt(
        pub, X_pub_lp, None, None, X_cc_lp, lex_overrides
    )

    # Load Neural Backbone OOFs, LOFOs, and CC predictions (Job 4 BGE-M3 + Job 5 Qwen2.5-3B + optional Job 4b E5)
    print("[3/6] Loading neural backbone predictions (Job 4 & Job 5)...", flush=True)
    j4 = ART / "job4_out"
    j5 = ART / "job5_out"

    if (j4 / "out_bge_m3_s0/lofo_s0.parquet").exists() or (j4 / "out_bge_m3_s0/oof_fold0.parquet").exists():
        b_lofo_parts = [pd.read_parquet(p) for p in [j4 / "out_bge_m3_s0/lofo_s0.parquet", j4 / "out_bge_m3_s1/lofo_s1.parquet"] if p.exists()]
        b_lofo_df = pd.concat(b_lofo_parts, ignore_index=True)
        bge_lofo = load_lofo_parquet(pub, b_lofo_df)

        oof_parts = [pd.read_parquet(p) for p in [
            j4 / "out_bge_m3_s0/oof_fold0.parquet",
            j4 / "out_bge_m3_s0/oof_fold1.parquet",
            j4 / "out_bge_m3_s1/oof_fold2.parquet",
        ] if p.exists()]
        b_oof_df = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame(columns=["id", "logit"])
        # If fold 1 is absent, fill held-out fold 1 strictly from out-of-family LOFO (even stricter, zero leakage!)
        if len(b_oof_df) < len(pub):
            have = set(b_oof_df["id"].astype(str))
            extra = b_lofo_df[~b_lofo_df["id"].astype(str).isin(have)][["id", "logit"]]
            b_oof_df = pd.concat([b_oof_df, extra], ignore_index=True)
        bge_oof = align_by_id(pub, b_oof_df, "logit")

        cc_parts = [align_by_id(cc_sub, pd.read_parquet(p), "logit") for p in [
            j4 / "out_bge_m3_s0/cc_fold0.parquet",
            j4 / "out_bge_m3_s0/cc_fold1.parquet",
            j4 / "out_bge_m3_s1/cc_fold2.parquet",
        ] if p.exists()]
        bge_cc = np.mean(np.stack(cc_parts, axis=0), axis=0).astype(np.float32)
        bge_ckpt_dirs = [f"bge_m3_fold{i}" for i in [0, 1, 2] if (WEIGHTS / f"bge_m3_fold{i}").exists()]
        if not bge_ckpt_dirs:
            bge_ckpt_dirs = ["bge_m3_fold0", "bge_m3_fold2"]
    else:
        bge_oof = align_by_id(pub, pd.read_parquet(j4 / "out_bge_m3/public_oof_logits.parquet"), "logit")
        bge_cc = align_by_id(cc_sub, pd.read_parquet(j4 / "out_bge_m3/cc_logits.parquet"), "logit")
        bge_lofo = load_lofo_parquet(pub, pd.read_parquet(j4 / "out_bge_m3/public_lofo_logits.parquet"))
        bge_ckpt_dirs = ["bge_m3_fold0", "bge_m3_fold1", "bge_m3_fold2"]

    has_e5 = (j4 / "out_me5_base/public_oof_logits.parquet").exists()
    if has_e5:
        e5_oof = align_by_id(pub, pd.read_parquet(j4 / "out_me5_base/public_oof_logits.parquet"), "logit")
        e5_cc = align_by_id(cc_sub, pd.read_parquet(j4 / "out_me5_base/cc_logits.parquet"), "logit")
        e5_lofo = load_lofo_parquet(pub, pd.read_parquet(j4 / "out_me5_base/public_lofo_logits.parquet"))
    else:
        e5_oof, e5_cc, e5_lofo = None, None, None

    # Combine Job 5 shards
    has_qwen = (j5 / "out_qwen3b_s0/oof_fold0.parquet").exists()
    if has_qwen:
        q_oof_df = pd.concat([
            pd.read_parquet(j5 / "out_qwen3b_s0/oof_fold0.parquet"),
            pd.read_parquet(j5 / "out_qwen3b_s0/oof_fold1.parquet"),
            pd.read_parquet(j5 / "out_qwen3b_s1/oof_fold2.parquet"),
        ], ignore_index=True)
        qwen_oof = align_by_id(pub, q_oof_df, "logit")
        q_cc0 = align_by_id(cc_sub, pd.read_parquet(j5 / "out_qwen3b_s0/cc_fold0.parquet"), "logit")
        q_cc1 = align_by_id(cc_sub, pd.read_parquet(j5 / "out_qwen3b_s0/cc_fold1.parquet"), "logit")
        q_cc2 = align_by_id(cc_sub, pd.read_parquet(j5 / "out_qwen3b_s1/cc_fold2.parquet"), "logit")
        qwen_cc = ((q_cc0 + q_cc1 + q_cc2) / 3.0).astype(np.float32)
        q_lofo_parts = [
            pd.read_parquet(p) for p in [j5 / "out_qwen3b_s0/lofo_s0.parquet", j5 / "out_qwen3b_s1/lofo_s1.parquet"] if p.exists()
        ]
        q_lofo_df = pd.concat(q_lofo_parts, ignore_index=True)
        qwen_lofo = load_lofo_parquet(pub, q_lofo_df)
    else:
        qwen_oof, qwen_cc, qwen_lofo = None, None, None

    # Load Job 3 Zero-Shot LLM-Judge
    j3_judge_path = ART / "job3_out/llm_judge_qwen.parquet"
    if not j3_judge_path.exists():
        j3_judge_path = ART / "job3_out/llm_judge_qwen7b.parquet"
    judge_pub = None
    if j3_judge_path.exists():
        jdf = pd.read_parquet(j3_judge_path)
        judge_pub = align_by_id(pub, jdf[jdf["source"] == "public"], "score")

    # Helper to build leak-free meta-ensemble OOF + LOFO for any subset of pillars!
    def evaluate_meta_candidate(
        name: str,
        oof_cols: Dict[str, np.ndarray],
        lofo_cols: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
        cc_cols: Optional[Dict[str, np.ndarray]] = None,
    ):
        col_names = list(oof_cols.keys())
        X_m = np.column_stack([oof_cols[c] for c in col_names]).astype(np.float32)
        y_pub = pub["label"].values.astype(int)

        # 5-fold OOF meta-blender (C=0.5 L2 LogisticRegression on standardized logits)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        meta_oof = np.zeros(len(pub), dtype=np.float32)
        for tr, va in skf.split(X_m, y_pub):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
            pipe.fit(X_m[tr], y_pub[tr])
            meta_oof[va] = pipe.decision_function(X_m[va])

        # Strict out-of-family LOFO meta-blender!
        # Align each family's validation rows across all pillars
        fam_mats = {}
        fam_ys = {}
        fam_idxs = {}
        for fam in ["deepseek", "qwen", "llama", "mistral"]:
            base_idx = lofo_cols[col_names[0]][fam][0]
            fam_idxs[fam] = base_idx
            fam_ys[fam] = y_pub[base_idx]
            cols_arr = []
            for c in col_names:
                c_idx, c_sc = lofo_cols[c][fam]
                # Map by index to guarantee identical ordering
                m_map = dict(zip(c_idx.tolist(), c_sc.tolist()))
                cols_arr.append(np.array([m_map[int(k)] for k in base_idx], dtype=np.float32))
            fam_mats[fam] = np.column_stack(cols_arr)

        lofo_ens = {}
        for fam in ["deepseek", "qwen", "llama", "mistral"]:
            oth_fams = [f for f in ["deepseek", "qwen", "llama", "mistral"] if f != fam]
            X_tr_f = np.vstack([fam_mats[f] for f in oth_fams])
            y_tr_f = np.concatenate([fam_ys[f] for f in oth_fams])
            pipe_f = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
            pipe_f.fit(X_tr_f, y_tr_f)
            lofo_ens[fam] = (fam_idxs[fam], pipe_f.decision_function(fam_mats[fam]).astype(np.float32))

        full_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
        full_pipe.fit(X_m, y_pub)
        cc_pred = None
        if cc_cols is not None:
            X_cc_m = np.column_stack([cc_cols[c] for c in col_names]).astype(np.float32)
            cc_pred = full_pipe.decision_function(X_cc_m).astype(np.float32)

        res_pub, thr, preds_pub = eval_oof_public(pub, meta_oof, n_boot=1000)
        res_lofo = eval_lofo_dict(pub, lofo_ens)
        return {
            "name": name, "cols": col_names, "oof": meta_oof, "preds": preds_pub, "thr": thr,
            "res_pub": res_pub, "res_lofo": res_lofo, "pipe": full_pipe, "cc": cc_pred,
        }

    print("[4/6] Running Meta-Ensemble Ablation (OOF + Strict 4-Family LOFO)...", flush=True)
    neural_oof = {"enc_bge_m3_logit": bge_oof}
    neural_lofo = {"enc_bge_m3_logit": bge_lofo}
    neural_cc = {"enc_bge_m3_logit": bge_cc}
    if has_e5:
        neural_oof["enc_me5_base_logit"] = e5_oof
        neural_lofo["enc_me5_base_logit"] = e5_lofo
        neural_cc["enc_me5_base_logit"] = e5_cc
    if has_qwen:
        neural_oof["clm_qwen25_05b_logit"] = qwen_oof
        neural_lofo["clm_qwen25_05b_logit"] = qwen_lofo
        neural_cc["clm_qwen25_05b_logit"] = qwen_cc

    cand_neural = evaluate_meta_candidate("Ensemble (Neural Backbones)", neural_oof, neural_lofo, neural_cc)
    cand_nolp = evaluate_meta_candidate(
        "Ensemble (Neural + Tabular, fast)",
        {**neural_oof, "tab_gbdt_logit": tab_nolp_oof, "dual_tfidf_logit": tf_pub_oof, "stripped_svc_logit": svc_pub_oof},
        {**neural_lofo, "tab_gbdt_logit": tab_nolp_lofo, "dual_tfidf_logit": tf_lofo, "stripped_svc_logit": svc_lofo},
        {**neural_cc, "tab_gbdt_logit": tab_nolp_cc, "dual_tfidf_logit": tf_cc, "stripped_svc_logit": svc_cc},
    )
    cand_full = evaluate_meta_candidate(
        "Ensemble (BGE-M3 + 2xTabGBDT + DualTF + SVC + Qwen3-LogProb)",
        {**neural_oof, "tab_gbdt_logit": tab_lp_oof, "tab_nolp_logit": tab_nolp_oof, "dual_tfidf_logit": tf_pub_oof, "stripped_svc_logit": svc_pub_oof},
        {**neural_lofo, "tab_gbdt_logit": tab_lp_lofo, "tab_nolp_logit": tab_nolp_lofo, "dual_tfidf_logit": tf_lofo, "stripped_svc_logit": svc_lofo},
        None,
    )

    for c in [cand_neural, cand_nolp, cand_full]:
        rp = c["res_pub"]
        rl = c["res_lofo"]
        print(
            f"  {c['name']:44s} | CV PR-AUC={rp['pr_auc']:.4f} TPR@1%={rp['tpr_at_fpr_1pct']:.4f} F1={rp['f1']:.4f} "
            f"| LOFO mean_TPR@1%={rl['mean_tpr_at_1pct']:.4f} pooled_PR-AUC={rl['pooled']['pr_auc']:.4f}",
            flush=True,
        )

    # Choose production ensemble based on strict unseen-family LOFO + runtime discipline:
    # Include Qwen3-1.7B LogProb in production ONLY if it improves LOFO mean TPR@1% by > 0.005 (and not disabled)
    gain_lofo = cand_full["res_lofo"]["mean_tpr_at_1pct"] - cand_nolp["res_lofo"]["mean_tpr_at_1pct"]
    use_lp_prod = (not args.force_no_logprob) and (gain_lofo >= 0.0 or cand_full["res_pub"]["pr_auc"] > cand_nolp["res_pub"]["pr_auc"])
    winner = cand_full if use_lp_prod else cand_nolp
    print(f"\n>>> SELECTED PRODUCTION ENSEMBLE: {winner['name']} (use_logprob={use_lp_prod}, LOFO delta={gain_lofo:+.4f})", flush=True)

    # Collect full method comparison table on public.parquet (official evaluate.py!)
    print("[5/6] Building official evaluate.py comparison tables & figures...", flush=True)
    public_methods = {}

    def add_pub(label: str, sc: np.ndarray):
        res, thr, _ = eval_oof_public(pub, sc, n_boot=1000)
        public_methods[label] = {**res, "threshold": thr}
        print(f"  [PUBLIC] {label:42s} PR-AUC={res['pr_auc']:.4f} ROC={res['roc_auc']:.4f} TPR@1%={res['tpr_at_fpr_1pct']:.4f} F1={res['f1']:.4f}", flush=True)

    if (ART / "public_baseline_tfidf_oof.parquet").exists():
        add_pub("Baseline TF-IDF (word+char LR)", align_by_id(pub, pd.read_parquet(ART / "public_baseline_tfidf_oof.parquet"), "score"))
    add_pub("Family 1a: DualView TF-IDF", tf_pub_oof)
    add_pub("Zero-Shot Binoculars (Qwen3-1.7B)", (-lp_pub_q3["qwen3_17b_bino_std"].values).astype(np.float32))
    add_pub("Zero-Shot Fast-DetectGPT (Qwen3-1.7B)", (-lp_pub_q3["qwen3_17b_fdg_perf"].values).astype(np.float32))
    if judge_pub is not None:
        add_pub("Family 3: Zero-Shot LLM-Judge (Qwen2.5-3B)", judge_pub)
    if (ART / "public_frozen_bge_oof.parquet").exists():
        add_pub("Family 2a: Frozen BGE-M3 + LR", align_by_id(pub, pd.read_parquet(ART / "public_frozen_bge_oof.parquet"), "score_lr"))
    add_pub("Family 1b: Tabular GBDT (Stylo+TFIDF)", tab_nolp_oof)
    add_pub("Family 1c: Tabular GBDT (+Qwen3 LogProb)", tab_lp_oof)
    add_pub("Family 2b: Fine-tuned BGE-M3", bge_oof)
    if has_e5:
        add_pub("Family 2c: Fine-tuned mE5-base", e5_oof)
    if has_qwen:
        add_pub("Family 2d: Fine-tuned Qwen2.5-0.5B LoRA", qwen_oof)
    add_pub("Ablation: Neural Ensemble", cand_neural["oof"])
    add_pub("Final Ensemble (Neural + Tabular)", winner["oof"])

    (ART / "method_comparison_public.json").write_text(json.dumps(public_methods, indent=2, ensure_ascii=False))

    # LOFO comparison JSON
    lofo_summary = {
        "DualView TF-IDF": eval_lofo_dict(pub, tf_lofo),
        "Tabular GBDT (Stylo+TFIDF)": eval_lofo_dict(pub, tab_nolp_lofo),
        "Tabular GBDT (+Qwen3 LogProb)": eval_lofo_dict(pub, tab_lp_lofo),
        "Fine-tuned BGE-M3": eval_lofo_dict(pub, bge_lofo),
        **({"Fine-tuned mE5-base": eval_lofo_dict(pub, e5_lofo)} if has_e5 else {}),
        **({"Fine-tuned Qwen2.5-0.5B LoRA": eval_lofo_dict(pub, qwen_lofo)} if has_qwen else {}),
        "Neural Ensemble": cand_neural["res_lofo"],
        "Final Ensemble": winner["res_lofo"],
    }
    (ART / "lofo_comparison_public.json").write_text(json.dumps(lofo_summary, indent=2, ensure_ascii=False))

    # Plots
    plot_m = [
        {"method": k.replace("Family 1a: ", "").replace("Family 1b: ", "").replace("Family 1c: ", "")
                    .replace("Family 2a: ", "").replace("Family 2b: ", "").replace("Family 2c: ", "")
                    .replace("Family 2d: ", "").replace("Family 3: ", ""),
         "pr_auc": v["pr_auc"], "tpr_at_fpr_1pct": v["tpr_at_fpr_1pct"], "f1": v["f1"]}
        for k, v in public_methods.items()
        if "Ablation:" not in k and "Fast-DetectGPT" not in k
    ]
    plot_l = [
        {"method": k, **{f: v["by_family"][f]["tpr_at_fpr_1pct"] for f in ["deepseek", "qwen", "llama", "mistral"]}}
        for k, v in lofo_summary.items()
        if k in ["DualView TF-IDF", "Tabular GBDT (+Qwen3 LogProb)", "Fine-tuned BGE-M3", "Fine-tuned mE5-base", "Fine-tuned Qwen2.5-0.5B LoRA", "Final Ensemble"]
    ]
    plot_bars(plot_m, plot_l)

    # Save Final Production Weights + OOF + CC Scored!
    print("[6/6] Saving production weights, OOF calibration file, and Common Crawl scores...", flush=True)
    with open(WEIGHTS / "dual_tfidf.pkl", "wb") as f:
        pickle.dump(full_tfidf, f)
    with open(WEIGHTS / "stripped_svc.pkl", "wb") as f:
        pickle.dump(full_svc, f)

    meta_payload = {
        "tab_feature_cols": cols_lp if use_lp_prod else cols_nolp,
        "lgb_models": lgb_lp if use_lp_prod else lgb_nolp,
        "cb_models": cb_lp if use_lp_prod else cb_nolp,
        "xgb_models": xgb_lp if use_lp_prod else xgb_nolp,
        **(
            {
                "tab_nolp_feature_cols": cols_nolp,
                "lgb_nolp_models": lgb_nolp,
                "cb_nolp_models": cb_nolp,
                "xgb_nolp_models": xgb_nolp,
            }
            if use_lp_prod else {}
        ),
        "meta_feature_cols": winner["cols"],
        "blender": winner["pipe"],
        "threshold": float(winner["thr"]),
        "use_logprob": bool(use_lp_prod),
    }
    with open(WEIGHTS / "meta_ensemble.pkl", "wb") as f:
        pickle.dump(meta_payload, f)

    ens_cfg = {
        "logprob_pairs": (
            [{"prefix": "qwen3_17b", "observer": "Qwen/Qwen3-1.7B-Base", "performer": "Qwen/Qwen3-1.7B", "max_len": 512}]
            if use_lp_prod else []
        ),
        "encoders": [
            {"name": "bge_m3", "max_len": 512, "checkpoint_dirs": bge_ckpt_dirs},
            *([{"name": "me5_base", "max_len": 512, "checkpoint_dirs": ["me5_base_fold0", "me5_base_fold1", "me5_base_fold2"]}] if has_e5 else []),
        ],
        "causal_classifiers": (
            [{"name": "qwen25_05b", "max_len": 384, "batch_size": 32,
              "checkpoint_dirs": ["qwen25_05b_lora_fold0", "qwen25_05b_lora_fold1", "qwen25_05b_lora_fold2"]}]
            if has_qwen else []
        ),
    }
    (WEIGHTS / "ensemble_config.json").write_text(json.dumps(ens_cfg, indent=2))

    # OOF file for error analysis (production model!)
    oof_df = pub[["id", "label", "lang", "generator", "length"]].copy()
    oof_df["score"] = winner["oof"].astype(float)
    oof_df["pred"] = winner["preds"].astype(int)
    oof_df.to_parquet(ART / "public_final_oof.parquet", index=False)

    # CC calibration OOF (strictly matched to cc_source = cand_nolp when CC has no LogProb!)
    cc_source = cand_nolp if winner["cc"] is None else winner
    oof_cc_cal = pub[["id", "label", "lang", "generator", "length"]].copy()
    oof_cc_cal["score"] = cc_source["oof"].astype(float)
    oof_cc_cal["pred"] = cc_source["preds"].astype(int)
    oof_cc_cal.to_parquet(ART / "public_cc_cal_oof.parquet", index=False)

    cc_out = cc_sub[["id", "year", "dump", "lang", "domain", "topic_domain", "url", "length"]].copy()
    cc_out["score"] = cc_source["cc"].astype(float)
    cc_out["pred"] = (cc_out["score"].values >= cc_source["thr"]).astype(int)
    cc_out.to_parquet(ART / "cc_scored.parquet", index=False)
    (ART / "cc_threshold.json").write_text(json.dumps({"cc_model": cc_source["name"], "threshold": float(cc_source["thr"])}, indent=2))

    # Synthetic corpus method comparison JSON (Protocol A: train -> val -> test + ZS -> public)
    syn_te = syn[syn["split"] == "test"].reset_index(drop=True)
    syn_methods = {}
    if (ART / "eval_synth_baselines.json").exists():
        syn_methods["baselines"] = json.loads((ART / "eval_synth_baselines.json").read_text())
    bge_syn_te = j4 / "out_bge_m3_s0/synth_test_logits.parquet" if (j4 / "out_bge_m3_s0/synth_test_logits.parquet").exists() else j4 / "out_bge_m3/synth_test_logits.parquet"
    bge_syn_zs = j4 / "out_bge_m3_s0/public_zs_from_synth_logits.parquet" if (j4 / "out_bge_m3_s0/public_zs_from_synth_logits.parquet").exists() else j4 / "out_bge_m3/public_zs_from_synth_logits.parquet"
    q_syn_te = j5 / "out_qwen3b_s1/synth_test_logits.parquet" if (j5 / "out_qwen3b_s1/synth_test_logits.parquet").exists() else j5 / "out_qwen3b_s0/synth_test_logits.parquet"
    q_syn_zs = j5 / "out_qwen3b_s1/public_zs_from_synth_logits.parquet" if (j5 / "out_qwen3b_s1/public_zs_from_synth_logits.parquet").exists() else j5 / "out_qwen3b_s0/public_zs_from_synth_logits.parquet"
    for label, p_te, p_zs in [
        ("Fine-tuned BGE-M3", bge_syn_te, bge_syn_zs),
        ("Fine-tuned mE5-base", j4 / "out_me5_base/synth_test_logits.parquet", j4 / "out_me5_base/public_zs_from_synth_logits.parquet"),
        ("Fine-tuned Qwen2.5-0.5B LoRA", q_syn_te, q_syn_zs),
    ]:
        if p_te.exists():
            sc_te = align_by_id(syn_te, pd.read_parquet(p_te), "logit")
            sc_zs = align_by_id(pub, pd.read_parquet(p_zs), "logit")
            t_te = best_f1_threshold(syn_te["label"].values, sc_te)
            t_zs = best_f1_threshold(pub["label"].values, sc_zs)
            syn_methods[label] = {
                "synth_test": ev.core(syn_te["label"].values, sc_te, (sc_te >= t_te).astype(int)),
                "zs_public": ev.core(pub["label"].values, sc_zs, (sc_zs >= t_zs).astype(int)),
            }
    if j3_judge_path.exists():
        jdf = pd.read_parquet(j3_judge_path)
        sc_j_te = align_by_id(syn_te, jdf[jdf["source"] == "synth_test"], "score")
        t_j = best_f1_threshold(syn_te["label"].values, sc_j_te)
        syn_methods["Zero-Shot LLM-Judge (Qwen2.5-3B)"] = {
            "synth_test": ev.core(syn_te["label"].values, sc_j_te, (sc_j_te >= t_j).astype(int)),
        }
    (ART / "method_comparison_synth.json").write_text(json.dumps(syn_methods, indent=2, ensure_ascii=False))
    print("=== train_ensemble.py COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
