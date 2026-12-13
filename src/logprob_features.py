"""
Multi-window Zero-Shot Dual-LM Feature Extractor (Binoculars + Fast-DetectGPT + DetectLLM-LRR + GLTR).

Shared between Kaggle feature extraction jobs and final `predict.py`.
Deterministic, FP32 logit statistics, safe on arbitrary document lengths (1 char to 650k+ chars).
"""
from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _set_deterministic(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _prepare_windows(
    texts: Sequence[str],
    tokenizer,
    max_len: int = 512,
    head_char_cap: int = 10000,
    tail_char_cap: int = 8000,
    min_tokens_for_tail: int = 640,
) -> Tuple[List[List[int]], List[Tuple[int, str]]]:
    """
    Create 1 or 2 token windows per document:
      - 'head': first `max_len` tokens of text[:head_char_cap]
      - 'tail': if len(text) > head_char_cap, last `max_len` tokens of text[-tail_char_cap:];
                else if len(head_tokens_full) > min_tokens_for_tail, last `max_len` tokens of head_tokens_full.
    Returns (list_of_token_id_lists, list_of_(doc_idx, kind)).
    """
    windows: List[List[int]] = []
    meta: List[Tuple[int, str]] = []

    for doc_idx, raw in enumerate(texts):
        s = raw if isinstance(raw, str) else ""
        if not s.strip():
            windows.append([])
            meta.append((doc_idx, "head"))
            continue

        head_str = s[:head_char_cap]
        ids_head_full = tokenizer.encode(head_str, add_special_tokens=True)
        head_ids = ids_head_full[:max_len]
        windows.append(head_ids)
        meta.append((doc_idx, "head"))

        if len(s) > head_char_cap:
            tail_str = s[-tail_char_cap:]
            ids_tail_full = tokenizer.encode(tail_str, add_special_tokens=True)
            tail_ids = ids_tail_full[-max_len:]
            if len(tail_ids) >= 16:
                windows.append(tail_ids)
                meta.append((doc_idx, "tail"))
        elif len(ids_head_full) > min_tokens_for_tail:
            tail_ids = ids_head_full[-max_len:]
            if len(tail_ids) >= 16:
                windows.append(tail_ids)
                meta.append((doc_idx, "tail"))

    return windows, meta


def _empty_window_stats(n_tok: int = 0) -> Dict[str, float]:
    return {
        "n_tok": float(n_tok),
        "bino_std": 1.0,
        "bino_rev": 1.0,
        "bino_sym": 1.0,
        "bino_perf_self": 1.0,
        "bino_obs_self": 1.0,
        "fdg_perf": 0.0,
        "fdg_obs": 0.0,
        "fdg_x_po": 0.0,
        "fdg_x_op": 0.0,
        "llr_mean": 0.0,
        "llr_std": 0.0,
        "nll_perf_mean": 5.0,
        "nll_perf_std": 0.0,
        "nll_perf_q10": 5.0,
        "nll_perf_q50": 5.0,
        "nll_perf_q90": 5.0,
        "nll_obs_mean": 5.0,
        "ent_perf_mean": 5.0,
        "ent_obs_mean": 5.0,
        "ent_diff": 0.0,
        "log_rank_perf_mean": 2.0,
        "log_rank_obs_mean": 2.0,
        "lrr_perf": 1.0,
        "lrr_obs": 1.0,
        "top1_perf": 0.0,
        "top10_perf": 0.0,
        "top100_perf": 0.0,
        "bino_q_min": 1.0,
        "bino_q_max": 1.0,
        "bino_q_std": 0.0,
        "fdg_q_max": 0.0,
    }


def _summarize_token_arrays(
    nll_obs: np.ndarray,
    nll_perf: np.ndarray,
    ent_obs: np.ndarray,
    ent_perf: np.ndarray,
    xppl_op: np.ndarray,
    xppl_po: np.ndarray,
    var_obs: np.ndarray,
    var_perf: np.ndarray,
    var_x_op: np.ndarray,
    var_x_po: np.ndarray,
    rank_obs: np.ndarray,
    rank_perf: np.ndarray,
) -> Dict[str, float]:
    n = len(nll_perf)
    if n < 2:
        return _empty_window_stats(n)

    eps = 1e-8
    m_nll_p = float(np.mean(nll_perf))
    m_nll_o = float(np.mean(nll_obs))
    m_ent_p = float(np.mean(ent_perf))
    m_ent_o = float(np.mean(ent_obs))
    m_x_op = float(np.mean(xppl_op))
    m_x_po = float(np.mean(xppl_po))

    bino_std = m_nll_p / (m_x_op + eps)
    bino_rev = m_nll_o / (m_x_po + eps)
    bino_sym = 0.5 * (bino_std + bino_rev)
    bino_perf_self = m_nll_p / (m_ent_p + eps)
    bino_obs_self = m_nll_o / (m_ent_o + eps)

    fdg_perf = float(np.sum(-nll_perf + ent_perf) / math.sqrt(max(float(np.sum(var_perf)), 0.0) + eps))
    fdg_obs = float(np.sum(-nll_obs + ent_obs) / math.sqrt(max(float(np.sum(var_obs)), 0.0) + eps))
    fdg_x_op = float(np.sum(-nll_perf + xppl_op) / math.sqrt(max(float(np.sum(var_x_op)), 0.0) + eps))
    fdg_x_po = float(np.sum(-nll_obs + xppl_po) / math.sqrt(max(float(np.sum(var_x_po)), 0.0) + eps))

    llr = nll_obs - nll_perf
    lr_p = np.log(np.maximum(rank_perf, 1.0))
    lr_o = np.log(np.maximum(rank_obs, 1.0))
    m_lr_p = float(np.mean(lr_p))
    m_lr_o = float(np.mean(lr_o))

    # Quarter-level consistency (catches noisy HTML header + clean LLM body)
    if n >= 32:
        q_edges = np.linspace(0, n, 5, dtype=int)
        q_binos = []
        q_fdgs = []
        for qi in range(4):
            a, b = int(q_edges[qi]), int(q_edges[qi + 1])
            if b - a >= 4:
                qb = float(np.mean(nll_perf[a:b]) / (np.mean(xppl_op[a:b]) + eps))
                qf = float(
                    np.sum(-nll_perf[a:b] + xppl_op[a:b])
                    / math.sqrt(max(float(np.sum(var_x_op[a:b])), 0.0) + eps)
                )
                q_binos.append(qb)
                q_fdgs.append(qf)
        bino_q_min = float(min(q_binos))
        bino_q_max = float(max(q_binos))
        bino_q_std = float(np.std(q_binos))
        fdg_q_max = float(max(q_fdgs))
    else:
        bino_q_min = bino_std
        bino_q_max = bino_std
        bino_q_std = 0.0
        fdg_q_max = fdg_x_op

    q10, q50, q90 = np.percentile(nll_perf, [10, 50, 90])

    out = {
        "n_tok": float(n),
        "bino_std": float(bino_std),
        "bino_rev": float(bino_rev),
        "bino_sym": float(bino_sym),
        "bino_perf_self": float(bino_perf_self),
        "bino_obs_self": float(bino_obs_self),
        "fdg_perf": float(fdg_perf),
        "fdg_obs": float(fdg_obs),
        "fdg_x_po": float(fdg_x_po),
        "fdg_x_op": float(fdg_x_op),
        "llr_mean": float(np.mean(llr)),
        "llr_std": float(np.std(llr)),
        "nll_perf_mean": m_nll_p,
        "nll_perf_std": float(np.std(nll_perf)),
        "nll_perf_q10": float(q10),
        "nll_perf_q50": float(q50),
        "nll_perf_q90": float(q90),
        "nll_obs_mean": m_nll_o,
        "ent_perf_mean": m_ent_p,
        "ent_obs_mean": m_ent_o,
        "ent_diff": float(m_ent_o - m_ent_p),
        "log_rank_perf_mean": m_lr_p,
        "log_rank_obs_mean": m_lr_o,
        "lrr_perf": float(m_nll_p / (m_lr_p + 1e-4)),
        "lrr_obs": float(m_nll_o / (m_lr_o + 1e-4)),
        "top1_perf": float(np.mean(rank_perf <= 1.0)),
        "top10_perf": float(np.mean(rank_perf <= 10.0)),
        "top100_perf": float(np.mean(rank_perf <= 100.0)),
        "bino_q_min": bino_q_min,
        "bino_q_max": bino_q_max,
        "bino_q_std": bino_q_std,
        "fdg_q_max": fdg_q_max,
    }
    # Guard against any NaN/inf
    for k, v in out.items():
        if not math.isfinite(v):
            out[k] = 0.0
    return out


@torch.inference_mode()
def _compute_batch_stats(
    obs_logits: torch.Tensor,
    perf_logits: torch.Tensor,
    targets: torch.Tensor,
    lengths: List[int],
    token_chunk: int = 128,
) -> List[Dict[str, float]]:
    """
    Compute exact FP32 per-token log-prob, cross-entropy, variance, and rank stats
    chunked to at most `token_chunk` total tokens at a time (< 350 MB peak VRAM even for V=152k).
    """
    B, L, V = perf_logits.shape
    dev = perf_logits.device
    flat_o = obs_logits.reshape(B * L, V)
    flat_p = perf_logits.reshape(B * L, V)
    flat_t = targets.reshape(B * L).to(dev)
    N = B * L

    out_arrays = {
        k: np.zeros(N, dtype=np.float32)
        for k in (
            "nll_o", "nll_p", "ent_o", "ent_p",
            "x_op", "x_po", "var_o", "var_p",
            "var_x_op", "var_x_po", "rank_o", "rank_p",
        )
    }

    for s in range(0, N, token_chunk):
        e = min(N, s + token_chunk)
        z_o = flat_o[s:e].to(dev, dtype=torch.float32)
        z_p = flat_p[s:e].to(dtype=torch.float32)
        tgt = flat_t[s:e].unsqueeze(-1)  # [C, 1]

        tgt_z_o = z_o.gather(-1, tgt)
        tgt_z_p = z_p.gather(-1, tgt)
        rank_o = (z_o > tgt_z_o).sum(dim=-1) + 1
        rank_p = (z_p > tgt_z_p).sum(dim=-1) + 1

        lp_o = torch.log_softmax(z_o, dim=-1)
        del z_o
        lp_p = torch.log_softmax(z_p, dim=-1)
        del z_p

        tgt_lp_o = lp_o.gather(-1, tgt).squeeze(-1)
        tgt_lp_p = lp_p.gather(-1, tgt).squeeze(-1)

        p_o = lp_o.exp()
        ent_o = -(p_o * lp_o).sum(dim=-1)
        x_op = -(p_o * lp_p).sum(dim=-1)
        var_o = ((p_o * lp_o * lp_o).sum(dim=-1) - ent_o * ent_o).clamp_min(0.0)
        var_x_op = ((p_o * lp_p * lp_p).sum(dim=-1) - x_op * x_op).clamp_min(0.0)
        del p_o

        p_p = lp_p.exp()
        ent_p = -(p_p * lp_p).sum(dim=-1)
        x_po = -(p_p * lp_o).sum(dim=-1)
        var_p = ((p_p * lp_p * lp_p).sum(dim=-1) - ent_p * ent_p).clamp_min(0.0)
        var_x_po = ((p_p * lp_o * lp_o).sum(dim=-1) - x_po * x_po).clamp_min(0.0)
        del p_p, lp_o, lp_p

        out_arrays["nll_o"][s:e] = (-tgt_lp_o).cpu().numpy()
        out_arrays["nll_p"][s:e] = (-tgt_lp_p).cpu().numpy()
        out_arrays["ent_o"][s:e] = ent_o.cpu().numpy()
        out_arrays["ent_p"][s:e] = ent_p.cpu().numpy()
        out_arrays["x_op"][s:e] = x_op.cpu().numpy()
        out_arrays["x_po"][s:e] = x_po.cpu().numpy()
        out_arrays["var_o"][s:e] = var_o.cpu().numpy()
        out_arrays["var_p"][s:e] = var_p.cpu().numpy()
        out_arrays["var_x_op"][s:e] = var_x_op.cpu().numpy()
        out_arrays["var_x_po"][s:e] = var_x_po.cpu().numpy()
        out_arrays["rank_o"][s:e] = rank_o.cpu().numpy()
        out_arrays["rank_p"][s:e] = rank_p.cpu().numpy()

    for k in out_arrays:
        out_arrays[k] = out_arrays[k].reshape(B, L)

    results: List[Dict[str, float]] = []
    for i, n_valid in enumerate(lengths):
        results.append(
            _summarize_token_arrays(
                out_arrays["nll_o"][i, :n_valid],
                out_arrays["nll_p"][i, :n_valid],
                out_arrays["ent_o"][i, :n_valid],
                out_arrays["ent_p"][i, :n_valid],
                out_arrays["x_op"][i, :n_valid],
                out_arrays["x_po"][i, :n_valid],
                out_arrays["var_o"][i, :n_valid],
                out_arrays["var_p"][i, :n_valid],
                out_arrays["var_x_op"][i, :n_valid],
                out_arrays["var_x_po"][i, :n_valid],
                out_arrays["rank_o"][i, :n_valid],
                out_arrays["rank_p"][i, :n_valid],
            )
        )
    return results


def extract_pair_features(
    texts: Sequence[str],
    observer_name: str,
    performer_name: str,
    prefix: str,
    max_len: int = 512,
    max_tokens_per_batch: int = 2048,
    dtype: torch.dtype | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Extract multi-window Binoculars + Fast-DetectGPT + DetectLLM features for a list of texts.
    Automatically splits observer/performer across 2 GPUs if >=2 GPUs are visible,
    otherwise places both on cuda:0 (or CPU if no CUDA).
    """
    _set_deterministic(42)
    t0 = time.time()

    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2:
        dev_obs = torch.device("cuda:0")
        dev_perf = torch.device("cuda:1")
    elif n_gpus == 1:
        dev_obs = torch.device("cuda:0")
        dev_perf = torch.device("cuda:0")
    else:
        dev_obs = torch.device("cpu")
        dev_perf = torch.device("cpu")

    if dtype is None:
        if n_gpus >= 1:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

    if verbose:
        print(
            f"[{prefix}] Loading {observer_name} ({dev_obs}) & {performer_name} ({dev_perf}) in {dtype}...",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(observer_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    obs_model = AutoModelForCausalLM.from_pretrained(
        observer_name, dtype=dtype, low_cpu_mem_usage=True
    ).to(dev_obs).eval()
    perf_model = AutoModelForCausalLM.from_pretrained(
        performer_name, dtype=dtype, low_cpu_mem_usage=True
    ).to(dev_perf).eval()

    try:
        windows, meta = _prepare_windows(texts, tokenizer, max_len=max_len)
        if verbose:
            print(
                f"[{prefix}] Prepared {len(windows)} windows for {len(texts)} docs in {time.time()-t0:.1f}s",
                flush=True,
            )

        # Sort non-trivial windows by length for minimal padding
        valid_indices = [i for i, w in enumerate(windows) if len(w) >= 2]
        valid_indices.sort(key=lambda i: len(windows[i]))

        win_stats: List[Dict[str, float]] = [_empty_window_stats(len(w)) for w in windows]

        # Build length-sorted dynamic batches
        batches: List[List[int]] = []
        cur_batch: List[int] = []
        for idx in valid_indices:
            wlen = len(windows[idx])
            if cur_batch and (len(cur_batch) + 1) * wlen > max_tokens_per_batch:
                batches.append(cur_batch)
                cur_batch = [idx]
            else:
                cur_batch.append(idx)
        if cur_batch:
            batches.append(cur_batch)

        pad_id = tokenizer.pad_token_id
        t_inf = time.time()
        done_wins = 0

        for bi, batch_idxs in enumerate(batches):
            seqs = [windows[i] for i in batch_idxs]
            max_b = max(len(s) for s in seqs)
            B = len(seqs)

            input_ids = torch.full((B, max_b), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((B, max_b), dtype=torch.long)
            valid_lens: List[int] = []
            for r, s in enumerate(seqs):
                input_ids[r, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn_mask[r, : len(s)] = 1
                valid_lens.append(len(s) - 1)

            with torch.inference_mode():
                out_o = obs_model(
                    input_ids=input_ids.to(dev_obs),
                    attention_mask=attn_mask.to(dev_obs),
                    use_cache=False,
                ).logits[:, :-1, :]
                out_p = perf_model(
                    input_ids=input_ids.to(dev_perf),
                    attention_mask=attn_mask.to(dev_perf),
                    use_cache=False,
                ).logits[:, :-1, :]

                # Align vocab size in case base/instruct differ by a few special tokens
                V = min(out_o.shape[-1], out_p.shape[-1])
                if out_o.shape[-1] != V:
                    out_o = out_o[..., :V]
                if out_p.shape[-1] != V:
                    out_p = out_p[..., :V]

                batch_res = _compute_batch_stats(
                    out_o, out_p, input_ids[:, 1:], valid_lens, token_chunk=128
                )
                del out_o, out_p

            for idx, st in zip(batch_idxs, batch_res):
                win_stats[idx] = st

            done_wins += B
            if verbose and ((bi + 1) % 100 == 0 or bi + 1 == len(batches)):
                el = time.time() - t_inf
                rate = done_wins / max(el, 1e-6)
                print(
                    f"[{prefix}] batch {bi+1}/{len(batches)} | {done_wins}/{len(valid_indices)} windows | {rate:.1f} win/s | {el:.1f}s",
                    flush=True,
                )
    finally:
        # Free GPU memory cleanly even on exception
        del obs_model, perf_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate head & tail stats per document
    head_by_doc: Dict[int, Dict[str, float]] = {}
    tail_by_doc: Dict[int, Dict[str, float]] = {}
    for st, (doc_idx, kind) in zip(win_stats, meta):
        if kind == "head":
            head_by_doc[doc_idx] = st
        else:
            tail_by_doc[doc_idx] = st

    rows: List[Dict[str, float]] = []
    core_keys = ["bino_std", "bino_rev", "bino_sym", "fdg_x_op", "fdg_x_po", "fdg_perf", "llr_mean", "lrr_perf"]
    for doc_idx in range(len(texts)):
        h = head_by_doc[doc_idx]
        t = tail_by_doc.get(doc_idx)
        row: Dict[str, float] = {f"{prefix}_{k}": v for k, v in h.items()}
        row[f"{prefix}_has_tail"] = 1.0 if t is not None else 0.0
        row[f"{prefix}_n_tok_tail"] = float(t["n_tok"]) if t is not None else 0.0
        for ck in core_keys:
            hv = h[ck]
            tv = t[ck] if t is not None else hv
            row[f"{prefix}_{ck}_tail"] = tv
            row[f"{prefix}_{ck}_mean"] = 0.5 * (hv + tv)
            row[f"{prefix}_{ck}_min"] = min(hv, tv)
            row[f"{prefix}_{ck}_max"] = max(hv, tv)
            row[f"{prefix}_{ck}_diff"] = tv - hv
        rows.append(row)

    df_out = pd.DataFrame(rows)
    if verbose:
        print(f"[{prefix}] Done! Extracted {df_out.shape[1]} features in {time.time()-t0:.1f}s", flush=True)
    return df_out
