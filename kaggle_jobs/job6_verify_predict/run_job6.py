"""
Kaggle Job 6: Full Production Robustness Scoring (623 docs, saved first in ~20s!)
AND End-to-End `predict.py` Determinism + Schema + GPU Timing Verification (2 runs on sample_input.jsonl).
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

t_start = time.time()
print("=== JOB 6: ROBUSTNESS SCORING + END-TO-END predict.py GPU VERIFICATION ===", flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)

try:
    import transformers
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    print("Preinstalled transformers:", transformers.__version__, flush=True)
    if ver < (4, 51):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0"], check=True)
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0"], check=True)

import numpy as np
import pandas as pd
import torch

WORK = Path("/kaggle/working")
IN_ROOT = Path("/kaggle/input")

def find_dir_containing(filename: str) -> Path:
    hits = list(IN_ROOT.rglob(filename))
    if not hits:
        print("DEBUG /kaggle/input:", list(IN_ROOT.glob("*/*"))[:30], flush=True)
        raise FileNotFoundError(f"{filename} not found under /kaggle/input")
    return hits[0].parent

BUNDLE = find_dir_containing("predict.py")
print("Bundle dir:", BUNDLE, "| Files:", sorted(p.name for p in BUNDLE.iterdir())[:20], flush=True)

REPO = WORK / "repo"
WDIR = REPO / "weights"
SDIR = REPO / "src"
WDIR.mkdir(parents=True, exist_ok=True)
SDIR.mkdir(parents=True, exist_ok=True)

shutil.copy2(BUNDLE / "predict.py", REPO / "predict.py")
if (BUNDLE / "src").is_dir():
    for f in (BUNDLE / "src").glob("*.py"):
        shutil.copy2(f, SDIR / f.name)
elif (BUNDLE / "src.zip").exists():
    with zipfile.ZipFile(BUNDLE / "src.zip") as zf:
        zf.extractall(SDIR)
    for f in SDIR.rglob("*.py"):
        if f.parent != SDIR:
            shutil.copy2(f, SDIR / f.name)
else:
    for f in BUNDLE.rglob("*.py"):
        if f.name != "predict.py":
            shutil.copy2(f, SDIR / f.name)

for fname in ["dual_tfidf.pkl", "stripped_svc.pkl", "meta_ensemble.pkl", "ensemble_config.json"]:
    if (BUNDLE / fname).exists():
        os.symlink(BUNDLE / fname, WDIR / fname)

for cname in ["bge_m3_fold0", "bge_m3_fold2"]:
    hits = [p.parent for p in IN_ROOT.rglob("slop_meta.json") if p.parent.name == cname]
    if hits:
        os.symlink(hits[0], WDIR / cname)
        print(f"Symlinked {cname} from {hits[0]}", flush=True)
    elif (BUNDLE / f"{cname}.tar").exists():
        t_ex = time.time()
        with tarfile.open(BUNDLE / f"{cname}.tar", "r:*") as tf:
            tf.extractall(WDIR)
        print(f"Extracted {cname}.tar in {time.time()-t_ex:.1f}s", flush=True)
    else:
        raise FileNotFoundError(f"Missing {cname}")

# ------------------------------------------------------------------
# PART 1 (FIRST, ~15s): Score ALL 623 robustness + nonweb_human docs!
# ------------------------------------------------------------------
sys.path.insert(0, str(SDIR))
from encoder_model import SlopEncoderModel, predict_encoder_logits, set_seed
from features import extract_features_df

set_seed(42)
rob_rows = [json.loads(line) for line in (BUNDLE / "robustness_all.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
rob_df = pd.DataFrame(rob_rows)
texts = rob_df["text"].tolist()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else torch.float32)

t_bge = time.time()
cfg = json.loads((WDIR / "ensemble_config.json").read_text())
enc_cfg = cfg["encoders"][0]
fold_logits = []
bs_enc = 32 if device.type == "cuda" else 8
for cdir in enc_cfg["checkpoint_dirs"]:
    m, tok, _ = SlopEncoderModel.load_checkpoint(WDIR / cdir, device=device, dtype=dtype)
    lg = predict_encoder_logits(m, tok, texts, device=device, max_len=int(enc_cfg["max_len"]), batch_size=bs_enc)
    fold_logits.append(lg)
    del m, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
dt_bge_623 = time.time() - t_bge
bge_mean = np.mean(np.stack(fold_logits, axis=0), axis=0).astype(np.float32)
pd.DataFrame({"id": rob_df["id"].astype(str), "bge_m3_logit": bge_mean}).to_parquet(WORK / "rob_bge_logits.parquet", index=False)
print(f"[PART 1] Scored {len(texts)} docs with 2-fold BGE-M3 in {dt_bge_623:.1f}s ({len(texts)/max(dt_bge_623,0.1):.1f} docs/s)", flush=True)

stylo_df = extract_features_df(texts)
with open(WDIR / "dual_tfidf.pkl", "rb") as f:
    tf_sc = pickle.load(f).decision_function(texts).astype(np.float32)
with open(WDIR / "stripped_svc.pkl", "rb") as f:
    svc_sc = pickle.load(f).decision_function(texts).astype(np.float32)
lp_all = pd.read_parquet(BUNDLE / "syn_rob_logprob_qwen3_17b.parquet")
q3_cols = [c for c in lp_all.columns if c.startswith("qwen3_17b_")]
lp_rob = pd.DataFrame({"id": rob_df["id"].astype(str)}).merge(
    lp_all[["id"] + q3_cols].assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id"),
    on="id", how="left",
)[q3_cols].fillna(0.0)

X_all = pd.concat([
    stylo_df.reset_index(drop=True),
    pd.DataFrame({"dual_tfidf_logit": tf_sc, "stripped_svc_logit": svc_sc, "enc_bge_m3_logit": bge_mean}),
    lp_rob.reset_index(drop=True),
], axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)

with open(WDIR / "meta_ensemble.pkl", "rb") as f:
    meta = pickle.load(f)

def _score_gbdt_group(feat_cols, lgb_list, cb_list, xgb_list):
    X_g = X_all.reindex(columns=feat_cols, fill_value=0.0).values.astype(np.float32)
    lgs = []
    for clf in lgb_list + cb_list + xgb_list:
        p = np.clip(clf.predict_proba(X_g)[:, 1], 1e-6, 1.0 - 1e-6)
        lgs.append(np.log(p / (1.0 - p)))
    return np.mean(np.stack(lgs, axis=0), axis=0).astype(np.float32)

X_all["tab_gbdt_logit"] = _score_gbdt_group(meta["tab_feature_cols"], meta["lgb_models"], meta.get("cb_models", []), meta.get("xgb_models", []))
if "tab_nolp_feature_cols" in meta:
    X_all["tab_nolp_logit"] = _score_gbdt_group(meta["tab_nolp_feature_cols"], meta["lgb_nolp_models"], meta.get("cb_nolp_models", []), meta.get("xgb_nolp_models", []))

X_meta = X_all.reindex(columns=meta["meta_feature_cols"], fill_value=0.0).values.astype(np.float32)
final_sc = np.where(np.isfinite(meta["blender"].decision_function(X_meta)), meta["blender"].decision_function(X_meta), 0.0).astype(np.float64)
final_pr = (final_sc >= float(meta["threshold"])).astype(int)
pd.DataFrame({"id": rob_df["id"].astype(str), "score": np.round(final_sc, 6), "pred": final_pr}).to_csv(WORK / "rob_final_preds.csv", index=False)
print(f"[PART 1] Saved rob_final_preds.csv ({len(rob_df)} rows) at t={time.time()-t_start:.1f}s", flush=True)

# ------------------------------------------------------------------
# PART 2: Exact End-to-End `predict.py` Run 1 + Run 2 on sample_input.jsonl!
# ------------------------------------------------------------------
sample_in = BUNDLE / "sample_input.jsonl"
pred1_path = WORK / "pred_sample_run1.csv"
pred2_path = WORK / "pred_sample_run2.csv"

t1 = time.time()
subprocess.run(
    [sys.executable, str(REPO / "predict.py"), "--input", str(sample_in), "--output", str(pred1_path), "--weights-dir", str(WDIR)],
    check=True,
)
dt_run1 = time.time() - t1

t2 = time.time()
subprocess.run(
    [sys.executable, str(REPO / "predict.py"), "--input", str(sample_in), "--output", str(pred2_path), "--weights-dir", str(WDIR)],
    check=True,
)
dt_run2 = time.time() - t2

p1 = pd.read_csv(pred1_path, dtype={"id": str})
p2 = pd.read_csv(pred2_path, dtype={"id": str})
assert list(p1.columns) == ["id", "score", "pred"]
assert np.isfinite(p1["score"].values).all()
assert set(p1["pred"].unique()).issubset({0, 1})
pred_match = bool((p1["pred"].values == p2["pred"].values).all())
max_diff = float(np.max(np.abs(p1["score"].values - p2["score"].values)))
assert pred_match and max_diff <= 1e-3

report = {
    "device": str(device),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "sample_n": int(len(p1)),
    "run1_sec_cold_hf": round(dt_run1, 2),
    "run2_sec_warm_cache": round(dt_run2, 2),
    "pred_identical_on_rerun": pred_match,
    "max_score_diff_on_rerun": max_diff,
    "rob_n": int(len(texts)),
    "bge_2fold_623docs_sec": round(dt_bge_623, 2),
    "bge_2fold_docs_per_sec": round(len(texts) / max(dt_bge_623, 0.1), 2),
    "total_job6_sec": round(time.time() - t_start, 2),
}
(WORK / "verify_report.json").write_text(json.dumps(report, indent=2))
print("=== JOB 6 COMPLETE ===", json.dumps(report, indent=2), flush=True)
