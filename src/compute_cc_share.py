"""
Compute corrected LLM prevalence in Common Crawl (2018-2026)
across years x languages x 15 thematic domains using the Rogan-Gladen estimator:
    p_hat = clip((q - FPR) / (TPR - FPR), 0, 1)
with joint nonparametric bootstrap 95% confidence intervals propagating both:
  (1) finite-sample variance of raw positive rate q on the Common Crawl slice, and
  (2) estimation variance of (TPR, FPR) on the held-out calibration/validation set (per language).

Outputs:
  - cc_share.csv  (exact required columns: year,lang,domain,n_docs,raw_share,corrected_share,ci_low,ci_high)
  - artifacts/cc_summary.json
  - artifacts/fig_cc_trends.png
  - artifacts/fig_cc_domains.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def rogan_gladen(q: float, tpr: float, fpr: float) -> float:
    denom = tpr - fpr
    if denom <= 1e-6:
        return float(np.clip(q, 0.0, 1.0))
    return float(np.clip((q - fpr) / denom, 0.0, 1.0))


def rogan_gladen_bootstrap(
    preds: np.ndarray,
    cal_y: np.ndarray,
    cal_p: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Returns (raw_share, corrected_share, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    n = len(preds)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    pos_cal = cal_p[cal_y == 1]
    neg_cal = cal_p[cal_y == 0]
    tpr_hat = float(pos_cal.mean()) if len(pos_cal) else 0.9
    fpr_hat = float(neg_cal.mean()) if len(neg_cal) else 0.02
    q_hat = float(preds.mean())
    p_hat = rogan_gladen(q_hat, tpr_hat, fpr_hat)

    q_b = rng.binomial(n, np.clip(q_hat, 0.0, 1.0), size=n_boot) / n
    tpr_b = rng.binomial(max(len(pos_cal), 1), np.clip(tpr_hat, 0.0, 1.0), size=n_boot) / max(len(pos_cal), 1)
    fpr_b = rng.binomial(max(len(neg_cal), 1), np.clip(fpr_hat, 0.0, 1.0), size=n_boot) / max(len(neg_cal), 1)
    denom = np.maximum(tpr_b - fpr_b, 1e-4)
    p_b = np.clip((q_b - fpr_b) / denom, 0.0, 1.0)
    lo, hi = np.percentile(p_b, [2.5, 97.5])
    return q_hat, p_hat, float(lo), float(hi)


def build_cc_share(
    cc_scored_path: Path,
    cal_oof_path: Path,
    out_csv: Path,
    threshold: float,
) -> None:
    cc = pd.read_parquet(cc_scored_path)
    cal = pd.read_parquet(cal_oof_path)  # columns: id, label, lang, score (strictly out-of-fold)

    cc["pred"] = (cc["score"].values >= threshold).astype(int)
    cal["pred"] = (cal["score"].values >= threshold).astype(int)

    # Calibration stats per language:
    # - TPR estimated strictly out-of-fold on public.parquet (held-out LLM docs)
    # - Domain-matched FPR estimated strictly on guaranteed pre-LLM 2018-2020 Common Crawl WET
    #   (leaving 2021 and 2022 completely untouched as independent pre-ChatGPT sanity-check years!).
    #   We also record naive public.parquet FPR for bias/domain-shift comparison in the report.
    cal_by_lang: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    cal_stats = {}
    cc_pre_cal = cc[cc["year"].isin([2018, 2019, 2020])]
    for lg in ["en", "ru", "all"]:
        sub_p = cal if lg == "all" else cal[cal["lang"] == lg]
        sub_c = cc_pre_cal if lg == "all" else cc_pre_cal[cc_pre_cal["lang"] == lg]
        pos_preds = sub_p.loc[sub_p["label"] == 1, "pred"].values.astype(int)
        neg_preds_cc = sub_c["pred"].values.astype(int)
        neg_preds_pub = sub_p.loc[sub_p["label"] == 0, "pred"].values.astype(int)
        y_cal = np.concatenate([np.ones(len(pos_preds), dtype=int), np.zeros(len(neg_preds_cc), dtype=int)])
        p_cal = np.concatenate([pos_preds, neg_preds_cc])
        cal_by_lang[lg] = (y_cal, p_cal)
        cal_stats[lg] = {
            "n_pos_pub": int(len(pos_preds)),
            "n_neg_cc_2018_2020": int(len(neg_preds_cc)),
            "tpr_pub": float(pos_preds.mean()) if len(pos_preds) else 0.0,
            "fpr_cc_2018_2020": float(neg_preds_cc.mean()) if len(neg_preds_cc) else 0.0,
            "fpr_pub_markdown_shifted": float(neg_preds_pub.mean()) if len(neg_preds_pub) else 0.0,
        }
    print(f"Domain-Matched Calibration at threshold={threshold:.4f}:", json.dumps(cal_stats, indent=2), flush=True)

    rows = []

    # 1. Year x Lang overall aggregates (domain = "ALL") + Year x "all"
    for (yr, lg), g in cc.groupby(["year", "lang"]):
        cy, cp = cal_by_lang.get(lg, cal_by_lang["all"])
        raw, corr, lo, hi = rogan_gladen_bootstrap(g["pred"].values, cy, cp, n_boot=2000, seed=42 + int(yr))
        rows.append({
            "year": int(yr), "lang": str(lg), "domain": "ALL",
            "n_docs": int(len(g)), "raw_share": round(raw, 6),
            "corrected_share": round(corr, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
        })
    for yr, g in cc.groupby("year"):
        cy, cp = cal_by_lang["all"]
        raw, corr, lo, hi = rogan_gladen_bootstrap(g["pred"].values, cy, cp, n_boot=2000, seed=70 + int(yr))
        rows.append({
            "year": int(yr), "lang": "all", "domain": "ALL",
            "n_docs": int(len(g)), "raw_share": round(raw, 6),
            "corrected_share": round(corr, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
        })

    # 2. All 15 thematic topic_domain categories (year x lang x topic_domain, plus lang="all")
    topic_col = "topic_domain" if "topic_domain" in cc.columns else "domain"
    topics = sorted(cc[topic_col].dropna().unique().tolist())

    for dom in topics:
        sub_dom = cc[cc[topic_col] == dom]
        # Combined EN+RU per year for tight CIs
        for yr, g in sub_dom.groupby("year"):
            if len(g) < 5:
                continue
            cy, cp = cal_by_lang["all"]
            raw, corr, lo, hi = rogan_gladen_bootstrap(g["pred"].values, cy, cp, n_boot=1500, seed=200 + int(yr))
            rows.append({
                "year": int(yr), "lang": "all", "domain": str(dom),
                "n_docs": int(len(g)), "raw_share": round(raw, 6),
                "corrected_share": round(corr, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
            })
        # Per-language per year where sample size >= 8
        for (yr, lg), g in sub_dom.groupby(["year", "lang"]):
            if len(g) < 8:
                continue
            cy, cp = cal_by_lang.get(lg, cal_by_lang["all"])
            raw, corr, lo, hi = rogan_gladen_bootstrap(g["pred"].values, cy, cp, n_boot=1500, seed=300 + int(yr))
            rows.append({
                "year": int(yr), "lang": str(lg), "domain": str(dom),
                "n_docs": int(len(g)), "raw_share": round(raw, 6),
                "corrected_share": round(corr, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
            })

    # 3. Bonus concrete host slice (blogspot.com - largest single UGC host in open web sample)
    if "domain" in cc.columns and topic_col != "domain":
        bs_df = cc[cc["domain"] == "blogspot.com"]
        for yr, g in bs_df.groupby("year"):
            if len(g) < 5:
                continue
            cy, cp = cal_by_lang["all"]
            raw, corr, lo, hi = rogan_gladen_bootstrap(g["pred"].values, cy, cp, n_boot=1500, seed=400 + int(yr))
            rows.append({
                "year": int(yr), "lang": "all", "domain": "host:blogspot.com",
                "n_docs": int(len(g)), "raw_share": round(raw, 6),
                "corrected_share": round(corr, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
            })

    out_df = pd.DataFrame(rows)
    out_df["_ord"] = (out_df["domain"] != "ALL").astype(int)
    out_df = out_df.sort_values(["_ord", "domain", "lang", "year"]).drop(columns=["_ord"]).reset_index(drop=True)
    # Strict schema and finite guard
    expected_cols = ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
    out_df = out_df[expected_cols]
    assert not out_df.isna().any().any(), "NaN detected in cc_share.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}: {len(out_df)} rows across {out_df['domain'].nunique()} domain slices", flush=True)

    # Pre-2022 vs Post-2023 summary
    all_rows = out_df[(out_df["domain"] == "ALL") & (out_df["lang"].isin(["en", "ru"]))]
    pre22 = all_rows[all_rows["year"] <= 2021]
    post24 = all_rows[all_rows["year"] >= 2024]

    # Topic pre-2022 vs 2024-2026 summary table
    dom_comp = []
    for dom in topics:
        sub_d = cc[cc[topic_col] == dom]
        cy, cp = cal_by_lang["all"]
        pre = sub_d[sub_d["year"] <= 2021]
        post = sub_d[sub_d["year"] >= 2024]
        if len(post) < 10:
            continue
        r_pre, p_pre, lo_pre, hi_pre = rogan_gladen_bootstrap(pre["pred"].values, cy, cp, n_boot=1500, seed=7)
        r_post, p_post, lo_post, hi_post = rogan_gladen_bootstrap(post["pred"].values, cy, cp, n_boot=1500, seed=8)
        dom_comp.append({
            "domain": dom,
            "n_pre": int(len(pre)), "n_post": int(len(post)),
            "pre22_raw": round(r_pre, 5), "pre22_corr": round(p_pre, 5),
            "post24_raw": round(r_post, 5), "post24_corr": round(p_post, 5),
            "post24_ci_low": round(lo_post, 5), "post24_ci_high": round(hi_post, 5),
        })

    summary = {
        "threshold": float(threshold),
        "calibration": cal_stats,
        "total_cc_docs": int(len(cc)),
        "years": sorted(int(y) for y in cc["year"].unique()),
        "topics": topics,
        "pre2022_mean_raw": pre22.groupby("lang")["raw_share"].mean().round(5).to_dict(),
        "pre2022_mean_corrected": pre22.groupby("lang")["corrected_share"].mean().round(5).to_dict(),
        "post2024_mean_raw": post24.groupby("lang")["raw_share"].mean().round(5).to_dict(),
        "post2024_mean_corrected": post24.groupby("lang")["corrected_share"].mean().round(5).to_dict(),
        "by_year_lang": all_rows.to_dict(orient="records"),
        "by_topic_pre_vs_post": sorted(dom_comp, key=lambda x: -x["post24_corr"]),
    }
    (ART / "cc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Plot 1: Clean longitudinal trend 2018-2026 (EN & RU)
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    colors = {"en": "#1f77b4", "ru": "#c0392b"}
    names = {"en": "English", "ru": "Russian"}
    for lg in ["en", "ru"]:
        s = all_rows[all_rows["lang"] == lg].sort_values("year")
        ax.plot(s["year"], s["corrected_share"] * 100, marker="o", lw=2.0, color=colors[lg], label=f"{names[lg]} (Rogan-Gladen)")
        ax.fill_between(s["year"], s["ci_low"] * 100, s["ci_high"] * 100, color=colors[lg], alpha=0.16)
        ax.plot(s["year"], s["raw_share"] * 100, linestyle="--", lw=1.1, color=colors[lg], alpha=0.65, label=f"{names[lg]} (raw)")
    ax.axvline(2022.9, color="#555555", linestyle=":", lw=1.3, label="ChatGPT release (Nov 2022)")
    ax.set_xlabel("Common Crawl Year")
    ax.set_ylabel("Estimated LLM share (%)")
    ax.set_title("Common Crawl LLM Text Share by Year and Language (2018-2026)")
    ax.set_xticks(sorted(all_rows["year"].unique()))
    ax.set_ylim(bottom=-0.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(ART / "fig_cc_trends.png")
    plt.close(fig)

    # Plot 2: 15 thematic domains pre-2022 vs 2024-2026
    if dom_comp:
        dc = pd.DataFrame(dom_comp).sort_values("post24_corr", ascending=True)
        fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=160)
        y_pos = np.arange(len(dc))
        ax.barh(y_pos - 0.18, dc["pre22_corr"] * 100, height=0.34, color="#8da0cb", label="2018-2021 (pre-LLM)")
        ax.barh(y_pos + 0.18, dc["post24_corr"] * 100, height=0.34, color="#e67e22", label="2024-2026 (post-LLM)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['domain']} (n={r['n_post']})" for _, r in dc.iterrows()], fontsize=8.5)
        ax.set_xlabel("Rogan-Gladen corrected LLM share (%)")
        ax.set_title("LLM Text Share Across 15 Web Categories (2018-2021 vs 2024-2026)")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(ART / "fig_cc_domains.png")
        plt.close(fig)
    print("Saved CC trend and domain plots to artifacts/", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc-scored", required=True)
    ap.add_argument("--cal-oof", required=True)
    ap.add_argument("--out-csv", default=str(ROOT / "cc_share.csv"))
    ap.add_argument("--threshold", type=float, required=True)
    args = ap.parse_args()
    build_cc_share(Path(args.cc_scored), Path(args.cal_oof), Path(args.out_csv), args.threshold)


if __name__ == "__main__":
    main()
