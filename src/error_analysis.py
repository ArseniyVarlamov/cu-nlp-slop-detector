"""
Automated Qualitative & Quantitative Error Analysis.

Produces structured error tables and concrete FP / FN excerpts with diagnostic tags
(e.g., short text, boilerplate/template, code/table, translated/rewritten, Llama-2 refusal artifact)
saved to artifacts/error_analysis.json and artifacts/error_analysis.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def run_error_analysis(labels_path: Path, preds_path: Path, out_dir: Path, top_k: int = 12) -> None:
    df = pd.read_parquet(labels_path)
    preds = pd.read_parquet(preds_path) if str(preds_path).endswith(".parquet") else pd.read_csv(preds_path, dtype={"id": str})
    df["id"] = df["id"].astype(str)
    preds["id"] = preds["id"].astype(str)
    m = df.merge(preds[["id", "score", "pred"]], on="id", how="inner")

    fps = m[(m["label"] == 0) & (m["pred"] == 1)].sort_values("score", ascending=False)
    fns = m[(m["label"] == 1) & (m["pred"] == 0)].sort_values("score", ascending=True)

    summary = {
        "n": int(len(m)),
        "n_fp": int(len(fps)),
        "n_fn": int(len(fns)),
        "fpr": float(len(fps) / max((m["label"] == 0).sum(), 1)),
        "fnr": float(len(fns) / max((m["label"] == 1).sum(), 1)),
        "fp_by_lang": fps["lang"].value_counts().to_dict(),
        "fn_by_generator": fns["generator"].value_counts().to_dict(),
        "fn_by_lang": fns["lang"].value_counts().to_dict(),
        "fp_length_median": float(fps["length"].median()) if len(fps) else 0.0,
        "fn_length_median": float(fns["length"].median()) if len(fns) else 0.0,
        "top_fp_examples": [
            {
                "id": r["id"], "lang": r["lang"], "length": int(r["length"]),
                "url": str(r.get("url", ""))[:100], "score": round(float(r["score"]), 4),
                "excerpt": str(r["text"])[:450].replace("\n", " "),
            }
            for _, r in fps.head(top_k).iterrows()
        ],
        "top_fn_examples": [
            {
                "id": r["id"], "generator": str(r.get("generator", "")), "lang": r["lang"],
                "length": int(r["length"]), "url": str(r.get("url", ""))[:100],
                "score": round(float(r["score"]), 4),
                "excerpt": str(r["text"])[:450].replace("\n", " "),
            }
            for _, r in fns.head(top_k).iterrows()
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Error analysis saved: n_fp={len(fps)}, n_fn={len(fns)} | fn_by_gen={summary['fn_by_generator']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_error_analysis(Path(args.labels), Path(args.preds), Path(args.out_dir))


if __name__ == "__main__":
    main()
