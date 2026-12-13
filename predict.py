"""
Deterministic inference pipeline for web LLM-generated text detection.

Usage:
    python predict.py --input input.jsonl --output predictions.csv [--weights-dir weights]

Hardware:
    - Single GPU (16+ GB VRAM, tested on T4 15GB, designed for A100/H100 80GB) or CPU.
    - ~4 min on 3,000 documents on A100 80GB (~12-13 min on T4 15GB).
    - No external API calls, deterministic scores on rerun.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from encoder_model import SlopEncoderModel, predict_encoder_logits, set_seed
from features import extract_features_df
from llm_classifier import CausalSlopClassifier, predict_causal_logits
from logprob_features import extract_pair_features


def load_input_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append({
                "id": str(obj["id"]),
                "text": obj.get("text") if isinstance(obj.get("text"), str) else "",
            })
    df = pd.DataFrame(rows)
    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in input JSONL")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict LLM-generated text scores and binary labels.")
    ap.add_argument("--input", required=True, help="Path to input UTF-8 JSONL (id, text)")
    ap.add_argument("--output", required=True, help="Path to output CSV (id,score,pred)")
    ap.add_argument("--weights-dir", default=str(ROOT / "weights"), help="Directory containing downloaded model weights")
    ap.add_argument("--batch-size", type=int, default=16, help="Encoder inference batch size")
    ap.add_argument("--max-tokens-per-batch", type=int, default=2048, help="Token budget per batch for Dual-LM Binoculars")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(42)

    wdir = Path(args.weights_dir)
    cfg_path = wdir / "ensemble_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing {cfg_path}. Download weights first using the instructions in README.md."
        )
    cfg: Dict = json.loads(cfg_path.read_text(encoding="utf-8"))

    df = load_input_jsonl(Path(args.input))
    texts: List[str] = df["text"].tolist()
    n = len(df)
    print(f"[predict] Loaded {n} documents from {args.input}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    print(f"[predict] Device: {device} (n_gpus={torch.cuda.device_count()}), dtype={dtype}", flush=True)

    feature_frames: List[pd.DataFrame] = []

    # 1. Stylometric + structural features (CPU, ~2s)
    t_s = time.time()
    stylo_df = extract_features_df(texts)
    feature_frames.append(stylo_df)
    print(f"[predict] Extracted {stylo_df.shape[1]} stylometric features in {time.time()-t_s:.1f}s", flush=True)

    # 2. Dual-view TF-IDF & Stripped LinearSVC linear scores (CPU, ~3s)
    tfidf_pkl = wdir / "dual_tfidf.pkl"
    if tfidf_pkl.exists():
        t_s = time.time()
        with open(tfidf_pkl, "rb") as f:
            tfidf_model = pickle.load(f)
        tfidf_score = tfidf_model.decision_function(texts).astype(np.float32)
        feature_frames.append(pd.DataFrame({"dual_tfidf_logit": tfidf_score}))
        del tfidf_model
        print(f"[predict] Scored DualView TF-IDF in {time.time()-t_s:.1f}s", flush=True)

    svc_pkl = wdir / "stripped_svc.pkl"
    if svc_pkl.exists():
        t_s = time.time()
        with open(svc_pkl, "rb") as f:
            svc_model = pickle.load(f)
        svc_score = svc_model.decision_function(texts).astype(np.float32)
        feature_frames.append(pd.DataFrame({"stripped_svc_logit": svc_score}))
        del svc_model
        print(f"[predict] Scored Stripped LinearSVC in {time.time()-t_s:.1f}s", flush=True)

    # 3. Dual-LM Binoculars + Fast-DetectGPT + DetectLLM-LRR features (GPU)
    for pair in cfg.get("logprob_pairs", []):
        prefix = pair["prefix"]
        obs_name = pair["observer"]
        perf_name = pair["performer"]
        max_len = int(pair.get("max_len", 512))
        lp_df = extract_pair_features(
            texts,
            observer_name=obs_name,
            performer_name=perf_name,
            prefix=prefix,
            max_len=max_len,
            max_tokens_per_batch=args.max_tokens_per_batch,
            dtype=dtype,
            verbose=True,
        )
        feature_frames.append(lp_df)

    # 4. Fine-tuned multilingual encoders (BAAI/bge-m3)
    for enc_cfg in cfg.get("encoders", []):
        enc_name = enc_cfg["name"]
        enc_dirs = enc_cfg["checkpoint_dirs"]
        max_len = int(enc_cfg.get("max_len", 1024))
        fold_logits = []
        for cdir in enc_dirs:
            ckpt_path = wdir / cdir
            t_s = time.time()
            model, tok, _ = SlopEncoderModel.load_checkpoint(ckpt_path, device=device, dtype=dtype)
            lg = predict_encoder_logits(
                model, tok, texts, device=device, max_len=max_len, batch_size=args.batch_size
            )
            fold_logits.append(lg)
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[predict] Scored {enc_name} ({cdir}) in {time.time()-t_s:.1f}s", flush=True)
        mean_lg = np.mean(np.stack(fold_logits, axis=0), axis=0).astype(np.float32)
        feature_frames.append(pd.DataFrame({f"enc_{enc_name}_logit": mean_lg}))
        if len(fold_logits) > 1:
            std_lg = np.std(np.stack(fold_logits, axis=0), axis=0).astype(np.float32)
            feature_frames.append(pd.DataFrame({f"enc_{enc_name}_std": std_lg}))

    # 4b. LoRA-tuned Causal LM Sequence Classifiers (Qwen2.5-3B / Qwen3-4B)
    for clm_cfg in cfg.get("causal_classifiers", []):
        cname = clm_cfg["name"]
        cdirs = clm_cfg["checkpoint_dirs"]
        max_len = int(clm_cfg.get("max_len", 1024))
        cbs = int(clm_cfg.get("batch_size", max(4, args.batch_size // 2)))
        fold_logits = []
        for cdir in cdirs:
            ckpt_path = wdir / cdir
            t_s = time.time()
            model, tok, _ = CausalSlopClassifier.load_checkpoint(ckpt_path, device=device, dtype=dtype, merge_lora=True)
            lg = predict_causal_logits(
                model, tok, texts, device=device, max_len=max_len, batch_size=cbs
            )
            fold_logits.append(lg)
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[predict] Scored causal LM {cname} ({cdir}) in {time.time()-t_s:.1f}s", flush=True)
        mean_lg = np.mean(np.stack(fold_logits, axis=0), axis=0).astype(np.float32)
        feature_frames.append(pd.DataFrame({f"clm_{cname}_logit": mean_lg}))
        if len(fold_logits) > 1:
            std_lg = np.std(np.stack(fold_logits, axis=0), axis=0).astype(np.float32)
            feature_frames.append(pd.DataFrame({f"clm_{cname}_std": std_lg}))

    # 5. Assemble feature matrix & run calibrated meta-ensemble
    X_all = pd.concat(feature_frames, axis=1)
    X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    with open(wdir / "meta_ensemble.pkl", "rb") as f:
        meta = pickle.load(f)

    # Compute base tabular model scores (LightGBM + CatBoost + XGBoost)
    def _score_gbdt_group(feat_cols, lgb_list, cb_list, xgb_list):
        X_g = X_all.reindex(columns=feat_cols, fill_value=0.0).values.astype(np.float32)
        logits_g = []
        for clf in lgb_list:
            p = np.clip(clf.predict_proba(X_g)[:, 1], 1e-6, 1.0 - 1e-6)
            logits_g.append(np.log(p / (1.0 - p)))
        for clf in cb_list:
            p = np.clip(clf.predict_proba(X_g)[:, 1], 1e-6, 1.0 - 1e-6)
            logits_g.append(np.log(p / (1.0 - p)))
        for clf in xgb_list:
            p = np.clip(clf.predict_proba(X_g)[:, 1], 1e-6, 1.0 - 1e-6)
            logits_g.append(np.log(p / (1.0 - p)))
        return np.mean(np.stack(logits_g, axis=0), axis=0).astype(np.float32)

    X_all["tab_gbdt_logit"] = _score_gbdt_group(
        meta["tab_feature_cols"], meta["lgb_models"], meta.get("cb_models", []), meta.get("xgb_models", [])
    )
    if "tab_nolp_feature_cols" in meta:
        X_all["tab_nolp_logit"] = _score_gbdt_group(
            meta["tab_nolp_feature_cols"], meta["lgb_nolp_models"], meta.get("cb_nolp_models", []), meta.get("xgb_nolp_models", [])
        )

    # Final calibrated meta-blender
    meta_cols = meta["meta_feature_cols"]
    X_meta = X_all.reindex(columns=meta_cols, fill_value=0.0).values.astype(np.float32)
    final_scores = meta["blender"].decision_function(X_meta).astype(np.float64)

    # Strict finite guard
    final_scores = np.where(np.isfinite(final_scores), final_scores, 0.0)
    threshold = float(meta["threshold"])
    preds = (final_scores >= threshold).astype(int)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "id": df["id"].values,
        "score": np.round(final_scores, 6),
        "pred": preds,
    }).to_csv(out_path, index=False)

    print(
        f"[predict] Wrote {out_path} ({len(df)} rows, pred=1: {int(preds.sum())} / {len(df)} = {preds.mean():.3f}) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
