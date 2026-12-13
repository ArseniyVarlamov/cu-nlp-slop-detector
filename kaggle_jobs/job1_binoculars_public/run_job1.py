import base64, gzip, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("=== JOB 1 v2: ZERO-SHOT BINOCULARS + FAST-DETECTGPT ON PUBLIC.PARQUET ===", flush=True)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown", "transformers>=4.51.0", "accelerate"], check=True)

WORK = Path("/kaggle/working")
(WORK / "logprob_features.py").write_bytes(gzip.decompress(base64.b64decode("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")))
(WORK / "evaluate.py").write_bytes(gzip.decompress(base64.b64decode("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")))
sys.path.insert(0, str(WORK))

import gdown
import numpy as np
import pandas as pd
import torch
import evaluate as ev
from logprob_features import extract_pair_features

print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), "n_gpus:", torch.cuda.device_count(), flush=True)

pub_path = WORK / "public.parquet"
if not pub_path.exists():
    gdown.download(id="1nviTR4MK5eZL5CbjhAd1VVQbhaeLHBWk", output=str(pub_path), quiet=False)

df = pd.read_parquet(pub_path)
print("Loaded public.parquet:", df.shape, flush=True)

PAIRS = [
    ("qwen25_3b", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", 1536),
    ("qwen3_17b", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B", 1536),
    ("falcon3_3b", "tiiuae/Falcon3-3B-Base", "tiiuae/Falcon3-3B-Instruct", 1536),
]

all_feats = [df[["id"]].copy()]
summary = {}

for prefix, obs, perf, max_tok in PAIRS:
    print(f"\n========== EXTRACTING {prefix} ({obs} + {perf}) ==========", flush=True)
    t0 = time.time()
    try:
        fdf = extract_pair_features(
            df["text"].tolist(),
            observer_name=obs,
            performer_name=perf,
            prefix=prefix,
            max_len=512,
            max_tokens_per_batch=max_tok,
            dtype=torch.float16,
            verbose=True,
        )
        fdf.insert(0, "id", df["id"].values)
        out_p = WORK / f"public_logprob_{prefix}.parquet"
        fdf.to_parquet(out_p, index=False)
        all_feats.append(fdf.drop(columns=["id"]))

        pair_metrics = {}
        from sklearn.metrics import f1_score
        for col, sign in [
            (f"{prefix}_bino_std_mean", -1.0),
            (f"{prefix}_bino_std_min", -1.0),
            (f"{prefix}_bino_rev_mean", -1.0),
            (f"{prefix}_bino_sym_mean", -1.0),
            (f"{prefix}_bino_q_min", -1.0),
            (f"{prefix}_fdg_x_op_mean", 1.0),
            (f"{prefix}_fdg_x_op_max", 1.0),
            (f"{prefix}_fdg_x_po_mean", 1.0),
            (f"{prefix}_fdg_perf_mean", 1.0),
            (f"{prefix}_llr_mean_mean", 1.0),
            (f"{prefix}_lrr_perf_mean", 1.0),
        ]:
            s = sign * fdf[col].values
            y = df["label"].values
            qs = np.unique(np.quantile(s, np.linspace(0.05, 0.95, 181)))
            thr = float(qs[int(np.argmax([f1_score(y, s >= t) for t in qs]))])
            preds = pd.DataFrame({"id": df["id"], "score": s, "pred": (s >= thr).astype(int)})
            r = ev.evaluate(df, preds, n_boot=0)
            pair_metrics[col] = {
                "pr_auc": r["pr_auc"],
                "roc_auc": r["roc_auc"],
                "tpr_at_fpr_1pct": r["tpr_at_fpr_1pct"],
                "f1": r["f1"],
                "worst_gen_roc": r["worst_generator_roc_auc"],
                "by_gen_tpr1": {g: v["tpr_at_fpr_1pct"] for g, v in r["by_generator"].items()},
                "by_lang_prauc": {lg: v["pr_auc"] for lg, v in r["by_lang"].items()},
            }
            print(
                f"  [{col:28s}] PR-AUC={r['pr_auc']:.4f} | ROC={r['roc_auc']:.4f} | TPR@1%={r['tpr_at_fpr_1pct']:.4f} | F1={r['f1']:.4f} | worstGenROC={r['worst_generator_roc_auc']:.4f}",
                flush=True,
            )
        summary[prefix] = {"elapsed_s": time.time() - t0, "metrics": pair_metrics}
        hf_cache = Path.home() / ".cache/huggingface/hub"
        if hf_cache.exists():
            shutil.rmtree(hf_cache, ignore_errors=True)
    except Exception as e:
        print(f"ERROR on {prefix}: {e}", flush=True)
        traceback.print_exc()
        summary[prefix] = {"error": str(e)}

merged = pd.concat(all_feats, axis=1)
merged.to_parquet(WORK / "public_logprob_all3.parquet", index=False)
(WORK / "job1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("\n=== JOB 1 v2 FINISHED! Saved public_logprob_all3.parquet:", merged.shape, "===", flush=True)
