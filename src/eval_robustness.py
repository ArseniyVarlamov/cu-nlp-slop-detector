"""
Comprehensive Robustness Evaluation across all model families + final ensemble:
  1. Paraphrasing attack (180 cross-model paraphrased LLM texts vs public human baseline)
  2. Borderline human text light-edited by LLM (180 docs): score shift vs original unedited humans,
     positive-flag rate at main operating threshold, and distribution plot
  3. Short texts (<1,000 chars vs >=1,000 chars) on public.parquet and synthetic_corpus
  4. Non-web domains: forum_qa, scientific (arXiv), code_in_text (paired pre-2022 human vs LLM)

Outputs:
  - artifacts/robustness_eval.json
  - artifacts/fig_robustness_borderline.png
  - artifacts/fig_robustness_domains.png
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
WEIGHTS = ROOT / "weights"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter"))

import evaluate as ev
from features import extract_features_df


def align_scores(ids: pd.Series, pred_df: pd.DataFrame, col: str) -> np.ndarray:
    m = pd.DataFrame({"id": ids.astype(str)}).merge(
        pred_df[["id", col]].assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id"),
        on="id", how="left",
    )
    v = m[col].values.astype(np.float32)
    return np.where(np.isfinite(v), v, 0.0)


def score_tabular_only(texts, meta, tfidf_model, svc_model=None, lp_df: pd.DataFrame | None = None) -> np.ndarray:
    st = extract_features_df(list(texts))
    st["dual_tfidf_logit"] = tfidf_model.decision_function(list(texts)).astype(np.float32)
    if svc_model is not None:
        st["stripped_svc_logit"] = svc_model.decision_function(list(texts)).astype(np.float32)
    if lp_df is not None:
        X_all = pd.concat([st.reset_index(drop=True), lp_df.reset_index(drop=True)], axis=1)
    else:
        X_all = st
    X_tab = X_all.reindex(columns=meta["tab_feature_cols"], fill_value=0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    logits = []
    for clf in meta["lgb_models"]:
        p = np.clip(clf.predict_proba(X_tab)[:, 1], 1e-6, 1 - 1e-6)
        logits.append(np.log(p / (1 - p)))
    for clf in meta.get("cb_models", []):
        p = np.clip(clf.predict_proba(X_tab)[:, 1], 1e-6, 1 - 1e-6)
        logits.append(np.log(p / (1 - p)))
    return np.mean(np.stack(logits, axis=0), axis=0).astype(np.float32), st["dual_tfidf_logit"].values.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rob-final-preds", default=str(ART / "rob_final_preds.csv"),
                    help="CSV (id,score,pred) produced by predict.py on robustness + nonweb_human")
    args = ap.parse_args()

    pub = pd.read_parquet(ROOT / "starter/public.parquet")
    oof = pd.read_parquet(ART / "public_final_oof.parquet")
    rob = pd.read_parquet(DATA / "robustness_generated.parquet")
    nwh = pd.read_parquet(DATA / "nonweb_human.parquet")
    if "id" not in nwh.columns:
        nwh.insert(0, "id", nwh["source_id"].astype(str))
    with open(WEIGHTS / "meta_ensemble.pkl", "rb") as f:
        meta = pickle.load(f)
    with open(WEIGHTS / "dual_tfidf.pkl", "rb") as f:
        tfidf_model = pickle.load(f)
    svc_model = None
    if (WEIGHTS / "stripped_svc.pkl").exists():
        with open(WEIGHTS / "stripped_svc.pkl", "rb") as f:
            svc_model = pickle.load(f)
    thr = float(meta["threshold"])

    # Combine rob + nwh into one robustness table
    comb = pd.concat([
        rob[["id", "kind", "orig_id", "text", "label", "lang", "content_domain", "length"]],
        nwh[["id", "text", "label", "lang", "content_domain", "length"]].assign(kind="nonweb_human", orig_id=""),
    ], ignore_index=True)

    # Load Family 3 LLM-Judge scores on robustness + nonweb_human
    jp = ART / "job3_out/llm_judge_qwen.parquet"
    if not jp.exists():
        jp = ART / "job3_out/llm_judge_qwen7b.parquet"
    judge_df = pd.read_parquet(jp)
    j_pub = align_scores(pub["id"], judge_df[judge_df["source"] == "public"], "score")
    j_comb = align_scores(comb["id"], judge_df, "score")

    # Compute Family 1 Tabular GBDT scores on robustness + nonweb_human
    lp_j3 = pd.read_parquet(ART / "job3_out/syn_rob_logprob_qwen3_17b.parquet")
    q3_cols = [c for c in lp_j3.columns if c.startswith("qwen3_17b_")]
    lp_comb = pd.DataFrame({"id": comb["id"].astype(str)}).merge(
        lp_j3[["id"] + q3_cols].assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id"),
        on="id", how="left",
    )[q3_cols].fillna(0.0)
    tab_comb, tf_comb = score_tabular_only(comb["text"].tolist(), meta, tfidf_model, svc_model, lp_comb if meta.get("use_logprob") else None)

    # Load final ensemble scores on comb (from predict.py output on Kaggle GPU, OR reconstructed from Job4+Job5 if available)
    rob_csv = Path(args.rob_final_preds)
    if rob_csv.exists():
        rp = pd.read_csv(rob_csv, dtype={"id": str})
        ens_comb = align_scores(comb["id"], rp, "score")
        ens_source = str(rob_csv)
    else:
        raise FileNotFoundError(f"Missing {rob_csv}: run Kaggle verification kernel on robustness_all.jsonl first.")

    # Public human baseline OOF scores (for TPR@1%FPR on paraphrased attack)
    pub_hum_mask = pub["label"].values == 0
    pub_hum_ens = oof["score"].values[pub_hum_mask]
    fpr1_thr_ens = float(np.quantile(pub_hum_ens, 0.99))

    results: Dict = {"threshold": thr, "fpr1_threshold_public_humans": fpr1_thr_ens, "score_source": ens_source}

    # 1. Paraphrasing attack (paraphrased_llm vs public humans)
    para_mask = comb["kind"].values == "paraphrased_llm"
    para_df = comb[para_mask].reset_index(drop=True)
    para_ens = ens_comb[para_mask]
    para_tab = tab_comb[para_mask]
    para_j = j_comb[para_mask]

    # Compare against the EXACT original unparaphrased LLM docs in public.parquet!
    orig_map = dict(zip(oof["id"].astype(str), oof["score"].values))
    orig_ens = np.array([orig_map.get(str(x), np.nan) for x in para_df["orig_id"]], dtype=float)
    valid_o = np.isfinite(orig_ens)

    y_para_eval = np.concatenate([np.zeros(len(pub_hum_ens), dtype=int), np.ones(len(para_ens), dtype=int)])
    s_para_eval = np.concatenate([pub_hum_ens, para_ens])
    results["paraphrasing_attack"] = {
        "n_paraphrased": int(len(para_ens)),
        "orig_llm_recall_at_thr": float((orig_ens[valid_o] >= thr).mean()),
        "orig_llm_tpr_at_1pct_fpr": float((orig_ens[valid_o] >= fpr1_thr_ens).mean()),
        "paraphrased_recall_at_thr": float((para_ens >= thr).mean()),
        "paraphrased_tpr_at_1pct_fpr": float((para_ens >= fpr1_thr_ens).mean()),
        "paraphrased_vs_pub_humans_roc_auc": float(roc_auc_score(y_para_eval, s_para_eval)),
        "paraphrased_vs_pub_humans_pr_auc": float(average_precision_score(y_para_eval, s_para_eval)),
        "score_drop_median": float(np.median(orig_ens[valid_o] - para_ens[valid_o])),
        "tabular_recall_at_0": float((para_tab >= 0.0).mean()),
        "llm_judge_recall_at_0": float((para_j >= 0.0).mean()),
    }

    # 2. Borderline: Human text light copy-edited by LLM
    edit_mask = comb["kind"].values == "human_light_edited"
    edit_df = comb[edit_mask].reset_index(drop=True)
    edit_ens = ens_comb[edit_mask]
    orig_h_ens = np.array([orig_map.get(str(x), np.nan) for x in edit_df["orig_id"]], dtype=float)
    valid_h = np.isfinite(orig_h_ens)
    results["human_light_edited"] = {
        "n_edited": int(len(edit_ens)),
        "orig_human_flagged_rate_at_thr": float((orig_h_ens[valid_h] >= thr).mean()),
        "edited_human_flagged_rate_at_thr": float((edit_ens >= thr).mean()),
        "edited_human_flagged_rate_at_1pct_fpr": float((edit_ens >= fpr1_thr_ens).mean()),
        "orig_human_score_median": float(np.median(orig_h_ens[valid_h])),
        "edited_human_score_median": float(np.median(edit_ens)),
        "score_shift_median": float(np.median(edit_ens[valid_h] - orig_h_ens[valid_h])),
        "edited_score_q25_q50_q75": [round(float(q), 3) for q in np.quantile(edit_ens, [0.25, 0.50, 0.75])],
    }

    # 3. Short texts (<1,000 chars vs >=1,000 chars) on public.parquet (OOF)
    short_res = {}
    for bucket, mask in [
        ("short_<1000", pub["length"].values < 1000),
        ("medium_1000_3000", (pub["length"].values >= 1000) & (pub["length"].values < 3000)),
        ("long_>=3000", pub["length"].values >= 3000),
    ]:
        yb = pub["label"].values[mask]
        sb = oof["score"].values[mask]
        pb = oof["pred"].values[mask]
        short_res[bucket] = {
            "n": int(mask.sum()), "n_llm": int(yb.sum()),
            **ev.core(yb, sb, pb),
            "fpr_at_thr": float(pb[yb == 0].mean()) if (yb == 0).any() else 0.0,
        }
    results["length_buckets_public"] = short_res

    # 4. Non-web domains (forum_qa, scientific, code_in_text)
    nw_res = {}
    for dom in ["forum_qa", "scientific", "code_in_text"]:
        dm = comb["content_domain"].values == dom
        yd = comb["label"].values[dm].astype(int)
        sd_ens = ens_comb[dm]
        sd_tab = tab_comb[dm]
        sd_j = j_comb[dm]
        pd_ens = (sd_ens >= thr).astype(int)
        nw_res[dom] = {
            "n": int(dm.sum()), "n_human": int((yd == 0).sum()), "n_llm": int((yd == 1).sum()),
            "final_ensemble": {
                **ev.core(yd, sd_ens, pd_ens),
                "fpr_at_main_thr": float(pd_ens[yd == 0].mean()) if (yd == 0).any() else 0.0,
                "tpr_at_main_thr": float(pd_ens[yd == 1].mean()) if (yd == 1).any() else 0.0,
            },
            "tabular_gbdt_roc_auc": float(roc_auc_score(yd, sd_tab)),
            "tabular_gbdt_pr_auc": float(average_precision_score(yd, sd_tab)),
            "llm_judge_roc_auc": float(roc_auc_score(yd, sd_j)),
            "llm_judge_pr_auc": float(average_precision_score(yd, sd_j)),
        }
    results["nonweb_domains"] = nw_res

    (ART / "robustness_eval.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))

    # Plot 1: Score distributions (Original Human vs Light-Edited Human vs Paraphrased LLM vs Original LLM)
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=160)
    bins = np.linspace(-8, 7, 38)
    ax.hist(np.clip(orig_h_ens[valid_h], -8, 7), bins=bins, density=True, alpha=0.45, color="#1f77b4", label=f"Original human (n={int(valid_h.sum())})")
    ax.hist(np.clip(edit_ens, -8, 7), bins=bins, density=True, alpha=0.50, color="#f39c12", label=f"Human light-edited by LLM (n={len(edit_ens)})")
    ax.hist(np.clip(para_ens, -8, 7), bins=bins, density=True, alpha=0.50, color="#8e44ad", label=f"Paraphrased LLM attack (n={len(para_ens)})")
    ax.hist(np.clip(orig_ens[valid_o], -8, 7), bins=bins, density=True, alpha=0.40, color="#c0392b", label=f"Original LLM (n={int(valid_o.sum())})")
    ax.axvline(thr, color="#222222", linestyle="--", lw=1.4, label=f"Decision threshold ({thr:.2f})")
    ax.set_xlabel("Final ensemble logit score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution Shift under Paraphrasing and Light Copy-Editing")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(ART / "fig_robustness_borderline.png")
    plt.close(fig)

    # Plot 2: Non-web domains ROC-AUC / PR-AUC across detector families
    doms = ["forum_qa", "scientific", "code_in_text"]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
    x = np.arange(len(doms))
    w = 0.25
    ax.bar(x - w, [nw_res[d]["tabular_gbdt_pr_auc"] for d in doms], width=w, color="#7f8c8d", label="Tabular GBDT")
    ax.bar(x, [nw_res[d]["llm_judge_pr_auc"] for d in doms], width=w, color="#e67e22", label="Zero-Shot LLM-Judge")
    ax.bar(x + w, [nw_res[d]["final_ensemble"]["pr_auc"] for d in doms], width=w, color="#1f77b4", label="Final Ensemble")
    ax.set_xticks(x)
    ax.set_xticklabels(["Forum / Q&A", "Scientific (arXiv)", "Code in Text"], fontsize=9.5)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("PR-AUC")
    ax.set_title("Out-of-Domain Generalization on Non-Web Texts")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper center", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(ART / "fig_robustness_domains.png")
    plt.close(fig)
    print("Saved robustness evaluation & figures!", flush=True)


if __name__ == "__main__":
    main()
