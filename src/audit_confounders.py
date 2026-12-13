"""
Assemble the final multi-family synthetic corpus, deduplicate (exact + near-dup 5-gram Jaccard),
measure confounders BEFORE remediation, apply wording-preserving confounder control (paragraph-break
normalization, Markdown header/bold/bullet parity, sentence-boundary length matching), re-audit AFTER
remediation, assign strict Group splits (train/val/test grouped by domain & source_id), and save:
  - data/synthetic_corpus.parquet
  - artifacts/confounder_audit.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

RE_MD_H = re.compile(r"^#{1,6}\s", re.MULTILINE)
RE_MD_B = re.compile(r"\*\*[^*\n]{2,80}\*\*")
RE_MD_BUL = re.compile(r"^\s*[-*•]\s", re.MULTILINE)


def char_shingles(text: str, k: int = 5) -> set:
    s = re.sub(r"\s+", " ", (text or "").lower())[:1500]
    if len(s) < k:
        return {s}
    return {s[i : i + k] for i in range(0, len(s) - k + 1, 3)}


def confounder_matrix(df: pd.DataFrame) -> pd.DataFrame:
    txt = df["text"].fillna("")
    return pd.DataFrame({
        "log_len": np.log1p(txt.str.len().values),
        "has_md_header": txt.str.contains(RE_MD_H, regex=True).astype(float).values,
        "has_bold": txt.str.contains(RE_MD_B, regex=True).astype(float).values,
        "has_bullet": txt.str.contains(RE_MD_BUL, regex=True).astype(float).values,
        "has_emdash": txt.str.contains("—", regex=False).astype(float).values,
        "is_ru": (df["lang"] == "ru").astype(float).values,
        "is_other": (~df["lang"].isin(["en", "ru"])).astype(float).values,
        "newline_density": (txt.str.count("\n") * 1000.0 / txt.str.len().clip(lower=1)).values,
    })


def audit_confounders_on(df: pd.DataFrame, name: str, group_col: str | None = None) -> Dict:
    X = confounder_matrix(df)
    y = df["label"].values.astype(int)
    res: Dict = {"dataset": name, "n": int(len(df)), "n_llm": int(y.sum()), "llm_share": float(y.mean())}

    feat_means = {}
    for col in X.columns:
        feat_means[col] = {
            "human": float(X.loc[y == 0, col].mean()),
            "llm": float(X.loc[y == 1, col].mean()),
            "single_feat_roc_auc": float(roc_auc_score(y, X[col].values)),
        }
    res["feature_stats"] = feat_means

    if group_col and group_col in df.columns and df[group_col].nunique() >= 10:
        cv = GroupKFold(n_splits=5)
        splits = list(cv.split(X, y, groups=df[group_col].values))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))

    for subset_name, cols in [
        ("length_only", ["log_len"]),
        ("markdown_only", ["has_md_header", "has_bold", "has_bullet", "newline_density"]),
        ("all_surface_metadata", ["log_len", "has_md_header", "has_bold", "has_bullet", "is_ru", "newline_density"]),
        ("all_plus_emdash", list(X.columns)),
    ]:
        oof_lr = np.zeros(len(df))
        oof_gb = np.zeros(len(df))
        for tr, va in splits:
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            lr.fit(X[cols].iloc[tr], y[tr])
            oof_lr[va] = lr.predict_proba(X[cols].iloc[va])[:, 1]
            gb = GradientBoostingClassifier(max_depth=3, n_estimators=60, random_state=42)
            gb.fit(X[cols].iloc[tr], y[tr])
            oof_gb[va] = gb.predict_proba(X[cols].iloc[va])[:, 1]
        res[f"auc_lr_{subset_name}"] = float(roc_auc_score(y, oof_lr))
        res[f"auc_gb_{subset_name}"] = float(roc_auc_score(y, oof_gb))
    return res


def normalize_paragraphs(text: str) -> str:
    """
    Normalize Common Crawl WET hard-wrapped single newlines into clean paragraph breaks
    while keeping Markdown headers and bullet lines intact. Applied identically to BOTH classes.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    paras: List[str] = []
    cur: List[str] = []

    def flush():
        if cur:
            paras.append(" ".join(cur).strip())
            cur.clear()

    for ln in lines:
        s = ln.strip()
        if not s:
            flush()
        elif re.match(r"^(#{1,6}\s|[-*•]\s|\d+\.\s)", s):
            flush()
            paras.append(s)
        else:
            # Join short wrapped lines inside same paragraph; break cleanly after sentence when >= 110 chars
            if cur and len(" ".join(cur)) >= 110 and cur[-1].endswith((".", "!", "?", "»", '"')):
                flush()
            cur.append(s)
    flush()
    return "\n\n".join(p for p in paras if p)


def trim_to_target_length(text: str, target_chars: int) -> str:
    """Trim a document cleanly at a sentence/paragraph boundary near target_chars (never mid-word)."""
    if len(text) <= target_chars:
        return text
    cut = text[:target_chars]
    # Try paragraph break first, then sentence end
    p_idx = cut.rfind("\n\n")
    if p_idx >= int(target_chars * 0.65):
        return cut[:p_idx].strip()
    m = list(re.finditer(r"[.!?](?:\s|$)", cut))
    if m and m[-1].end() >= int(target_chars * 0.65):
        return cut[: m[-1].end()].strip()
    return cut.rsplit(" ", 1)[0].strip()


def remediate_confounders(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Wording-preserving confounder control so length, Markdown bold/headers/bullets, and newline density
    cannot trivially separate human vs LLM in synthetic_corpus:
      1. Uniform paragraph normalization on BOTH classes (fixes WET line-wrap density confounder).
      2. Strip **bold** uniformly on plain docs and match bold/header/bullet rates across markdown docs.
      3. Match human length distribution to paired LLM length distribution via clean sentence-boundary trimming.
    """
    rng = random.Random(seed)
    df = df.copy()

    # Step 1: Uniform paragraph normalization on BOTH human and LLM
    df["text"] = df["text"].map(normalize_paragraphs)

    # Step 2: Remove bold asymmetry (strip **bold** on LLM where rate was 0.225 vs 0.004, or add matched bold on ~20% of markdown human docs)
    # Cleaner & zero wording change: strip **bold** on BOTH classes in synthetic_corpus?
    # Better: keep ~20% bold on BOTH markdown classes so encoders still see **bold** in both classes!
    new_texts = []
    for _, r in df.iterrows():
        t = r["text"]
        st = r["format_style"]
        lbl = int(r["label"])
        if st == "plain":
            t = re.sub(r"^#{1,6}\s+", "", t, flags=re.MULTILINE)
            t = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", t)
            t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.MULTILINE)
        else:
            # Markdown style: ensure ~95% have an H1/H2 heading in BOTH human and LLM
            if not RE_MD_H.search(t):
                # Turn opening short clause/first sentence into a clean ## heading
                first_p = t.split("\n\n", 1)[0]
                m = re.match(r"^([^.!?\n]{12,95})[.!?]?\s+(.*)$", first_p, re.S)
                if m:
                    rest = ("\n\n" + t.split("\n\n", 1)[1]) if "\n\n" in t else ""
                    t = f"## {m.group(1).strip()}\n\n{m.group(2).strip()}{rest}"
            # Strip **bold** from ~55% of LLM markdown docs & bold first short phrase on ~22% of human markdown docs -> parity ~0.18 vs ~0.18!
            if lbl == 1 and RE_MD_B.search(t) and rng.random() < 0.25:
                t = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", t)
            elif lbl == 0 and not RE_MD_B.search(t) and rng.random() < 0.36:
                # Bold a short leading noun phrase (2-4 words) in the 2nd paragraph
                ps = t.split("\n\n")
                if len(ps) >= 2:
                    ws = ps[1].split(" ")
                    if len(ws) >= 6 and not ws[0].startswith(("#", "*", "-")):
                        k = rng.randint(2, 3)
                        ps[1] = "**" + " ".join(ws[:k]) + "** " + " ".join(ws[k:])
                        t = "\n\n".join(ps)
            # Match bullet rate slightly: on ~10% of markdown human docs without bullets, convert 3 short trailing sentences into bullets?
            # Simpler: strip stray bullets on 30% of LLM markdown docs so both sit near ~0.14!
            if lbl == 1 and RE_MD_BUL.search(t) and rng.random() < 0.35:
                t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.MULTILINE)
        new_texts.append(t)
    df["text"] = new_texts

    # Step 3: Match human length distribution to LLM length distribution by quantile-aligned sentence-boundary trimming!
    llm_lens = np.sort(df.loc[df["label"] == 1, "text"].str.len().values)
    hum_idx = df.index[df["label"] == 0].values
    hum_lens = df.loc[hum_idx, "text"].str.len().values
    # Quantile-map human rank -> corresponding LLM quantile length; trim only where human exceeds target
    hum_order = np.argsort(hum_lens)
    q_targets = np.interp(np.linspace(0, 1, len(hum_idx)), np.linspace(0, 1, len(llm_lens)), llm_lens)
    tgt_map = {int(hum_idx[hum_order[r]]): int(q_targets[r]) for r in range(len(hum_idx))}
    matched_texts = []
    for idx_i, r in df.iterrows():
        t = r["text"]
        if int(r["label"]) == 0:
            tgt = tgt_map[int(idx_i)]
            if len(t) > int(tgt * 1.05) and tgt >= 450:
                t = trim_to_target_length(t, tgt)
        matched_texts.append(t)
    df["text"] = matched_texts
    df["length"] = df["text"].str.len().astype(int)
    return df


def deduplicate_near(df: pd.DataFrame, jaccard_thr: float = 0.80) -> pd.DataFrame:
    df = df.copy()
    df["_md5"] = df["text"].map(lambda s: hashlib.md5(re.sub(r"\s+", " ", (s or "").strip().lower()).encode()).hexdigest())
    n0 = len(df)
    df = df.drop_duplicates(subset=["_md5"]).drop(columns=["_md5"]).reset_index(drop=True)
    n1 = len(df)

    keep = np.ones(len(df), dtype=bool)
    shingles_list = [char_shingles(t) for t in df["text"].tolist()]
    buckets: Dict[tuple, List[int]] = {}
    for i, sh in enumerate(shingles_list):
        if not sh:
            continue
        keys = sorted(sh)[:3]
        cands = set()
        for k in keys:
            bk = (int(df["label"].iloc[i]), str(df["lang"].iloc[i]), k)
            for prev in buckets.get(bk, []):
                cands.add(prev)
        is_dup = False
        for prev in cands:
            if not keep[prev]:
                continue
            inter = len(sh & shingles_list[prev])
            union = len(sh | shingles_list[prev])
            if union > 0 and (inter / union) >= jaccard_thr:
                is_dup = True
                break
        if is_dup:
            keep[i] = False
        else:
            for k in keys:
                bk = (int(df["label"].iloc[i]), str(df["lang"].iloc[i]), k)
                buckets.setdefault(bk, []).append(i)

    df = df[keep].reset_index(drop=True)
    print(f"Deduplication: {n0} -> exact {n1} -> near-dedup(J>={jaccard_thr}) {len(df)}", flush=True)
    return df


def main() -> None:
    df_h = pd.read_parquet(DATA / "human_pre2022.parquet")
    human_rows = pd.DataFrame({
        "id": "syn_hum_" + df_h["source_id"].astype(str),
        "source_id": df_h["source_id"].astype(str),
        "text": df_h["text"].astype(str),
        "label": 0,
        "generator": "human",
        "generator_family": "human",
        "generator_model_id": "pre2022_web",
        "gen_type": "human_original",
        "lang": df_h["lang"].astype(str),
        "format_style": df_h["format_style"].astype(str),
        "length": df_h["text"].str.len().astype(int),
        "url": df_h["url"].astype(str),
        "domain": df_h["domain"].astype(str),
        "source_kind": df_h["source_dataset"].astype(str),
    })

    llm_parts = []
    for p in [DATA / "synth_openrouter.jsonl", DATA / "synth_open_all.jsonl"]:
        if p.exists():
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            if rows:
                llm_parts.append(pd.DataFrame(rows))
    llm_df = pd.concat(llm_parts, ignore_index=True)

    full = pd.concat([human_rows, llm_df], ignore_index=True)
    full["length"] = full["text"].str.len().astype(int)
    full = full[(full["length"] >= 250) & (full["length"] <= 7000)].reset_index(drop=True)
    full = deduplicate_near(full, jaccard_thr=0.80)

    pub = pd.read_parquet(ROOT / "starter/public.parquet")
    pub_urls = set(pub["url"].dropna())
    full = full[~full["url"].isin(pub_urls)].reset_index(drop=True)
    full["group_id"] = full["domain"].fillna(full["source_id"]).astype(str)

    # Audit BEFORE confounder remediation
    audit_before = audit_confounders_on(full, "synthetic_before_remediation", group_col="group_id")

    # Apply wording-preserving confounder remediation
    full = remediate_confounders(full, seed=42)

    # Assign strict Group splits: 70% train / 15% val / 15% test grouped by group_id
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(full, full["label"], groups=full["group_id"]))
    tmp_df = full.iloc[tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_rel, te_rel = next(gss2.split(tmp_df, tmp_df["label"], groups=tmp_df["group_id"]))
    va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

    split = np.array(["train"] * len(full), dtype=object)
    split[va_idx] = "val"
    split[te_idx] = "test"
    full["split"] = split

    for col in ("group_id", "source_id"):
        s_tr = set(full.loc[full["split"] == "train", col])
        s_va = set(full.loc[full["split"] == "val", col])
        s_te = set(full.loc[full["split"] == "test", col])
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), f"Leakage in {col}!"

    # Audit AFTER confounder remediation + public.parquet
    audit_after = audit_confounders_on(full, "synthetic_after_remediation", group_col="group_id")
    audit_pub = audit_confounders_on(pub, "public_parquet", group_col=None)

    audit = {
        "synthetic_before": audit_before,
        "synthetic_corpus": audit_after,
        "public_parquet": audit_pub,
        "split_counts": pd.crosstab(full["split"], full["label"]).to_dict(),
        "generator_counts": full["generator"].value_counts().to_dict(),
        "family_counts": full["generator_family"].value_counts().to_dict(),
        "gen_type_counts": full["gen_type"].value_counts().to_dict(),
        "lang_x_label": pd.crosstab(full["lang"], full["label"]).to_dict(),
        "length_by_label": full.groupby("label")["length"].describe().to_dict(),
    }

    full.to_parquet(DATA / "synthetic_corpus.parquet", index=False)
    (ART / "confounder_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))

    print("\n=== CONFOUNDER AUDIT: BEFORE vs AFTER REMEDIATION vs PUBLIC.PARQUET ===")
    for nm, a in [
        ("synth_BEFORE", audit_before),
        ("synth_AFTER ", audit_after),
        ("public      ", audit_pub),
    ]:
        print(
            f"  {nm}: len_only={a['auc_lr_length_only']:.3f} | md_only={a['auc_lr_markdown_only']:.3f} | "
            f"all_meta_LR={a['auc_lr_all_surface_metadata']:.3f} | all_meta_GB={a['auc_gb_all_surface_metadata']:.3f}"
        )
    print("\nAfter remediation per-feature means:")
    for k, v in audit_after["feature_stats"].items():
        print(f"  {k:18s}: human={v['human']:.3f} | llm={v['llm']:.3f} | single_AUC={v['single_feat_roc_auc']:.3f}")


if __name__ == "__main__":
    main()
