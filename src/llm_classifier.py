"""
LoRA-tuned Causal LM Sequence Classifier (Qwen2.5-3B / Qwen3-4B) for multilingual web LLM-text detection.

Why this architecture excels on unseen generators at strict FPR=1%:
  - 3B–4B multilingual causal backbone already models fine-grained token predictability across 100+ languages
    AND distinguishes repetitive human HTML/web boilerplate from fluent LLM prose.
  - Pools [last_valid_token, second_half_mean_pool] -> LayerNorm -> Linear (FP32 head).
  - Saves ONLY the ~60 MB LoRA adapter + 50 KB head; `predict.py` merges adapter into base weights for
    fast (~90s / 3,000 docs on A100), deterministic, zero-API inference.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModel, AutoTokenizer

from encoder_model import set_seed


def encode_causal_head_tail(
    text: str,
    tokenizer,
    max_len: int = 768,
    head_ratio: float = 0.67,
) -> List[int]:
    """Identical head+tail causal tokenization used in both Kaggle Job 5 training and predict.py."""
    s = text if isinstance(text, str) else ""
    if len(s) > 24000:
        ids_h = tokenizer.encode(s[:14000], add_special_tokens=False)
        ids_t = tokenizer.encode(s[-10000:], add_special_tokens=False)
        n_h = int(max_len * head_ratio)
        body = ids_h[:n_h] + ids_t[-(max_len - n_h):]
    else:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) <= max_len:
            body = ids
        else:
            n_h = int(max_len * head_ratio)
            body = ids[:n_h] + ids[-(max_len - n_h):]
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    return [int(x) for x in body[:max_len]] if body else [int(eos)]


class CausalSlopClassifier(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.15,
        dtype: torch.dtype = torch.float16,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.base_model_name = base_model_name
        base = AutoModel.from_pretrained(
            base_model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        base.config.use_cache = False
        if gradient_checkpointing:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()

        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.backbone = get_peft_model(base, lcfg)
        h = int(base.config.hidden_size)
        self.norm = nn.LayerNorm(h * 2)
        self.drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(h * 2, 1)

    def _pool(self, hs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # hs: [B, L, H] (right-padded), attention_mask: [B, L]
        hs_f = hs.float()
        B, L, H = hs_f.shape
        lens = attention_mask.sum(dim=1).clamp_min(1)  # [B]
        last_idx = (lens - 1).view(B, 1, 1).expand(B, 1, H)
        last_tok = hs_f.gather(dim=1, index=last_idx).squeeze(1)  # [B, H]

        # Second-half mean pooling (positions >= len//2 are conditioned on rich document context)
        pos = torch.arange(L, device=hs.device).unsqueeze(0)  # [1, L]
        half_start = (lens // 2).unsqueeze(1)  # [B, 1]
        half_mask = ((pos >= half_start) & (attention_mask.bool())).unsqueeze(-1).float()
        # Fallback to full mask if document is 1 token
        denom = half_mask.sum(dim=1)
        use_full = (denom < 1.0).unsqueeze(-1)
        full_mask = attention_mask.unsqueeze(-1).float()
        eff_mask = torch.where(use_full, full_mask, half_mask)
        mean_pool = (hs_f * eff_mask).sum(dim=1) / eff_mask.sum(dim=1).clamp_min(1.0)
        return torch.cat([last_tok, mean_pool], dim=-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        feat = self._pool(out.last_hidden_state, attention_mask)
        return self.head(self.drop(self.norm(feat))).squeeze(-1)

    def save_checkpoint(self, save_dir: Path, tokenizer, meta: Dict) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(save_dir / "adapter")
        tokenizer.save_pretrained(save_dir)
        torch.save(
            {"norm": self.norm.float().state_dict(), "head": self.head.float().state_dict()},
            save_dir / "classifier_head.pt",
        )
        full_meta = {"base_model": self.base_model_name, **meta}
        (save_dir / "slop_meta.json").write_text(json.dumps(full_meta, indent=2, ensure_ascii=False))

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        merge_lora: bool = True,
    ) -> Tuple["CausalSlopClassifier", AutoTokenizer, Dict]:
        load_dir = Path(load_dir)
        meta = json.loads((load_dir / "slop_meta.json").read_text())
        base_name = meta["base_model"]
        tok = AutoTokenizer.from_pretrained(load_dir, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

        base = AutoModel.from_pretrained(base_name, dtype=dtype, low_cpu_mem_usage=True)
        base.config.use_cache = False
        peft_m = PeftModel.from_pretrained(base, load_dir / "adapter")
        if merge_lora:
            peft_m = peft_m.merge_and_unload()

        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.base_model_name = base_name
        obj.backbone = peft_m
        h = int(base.config.hidden_size)
        obj.norm = nn.LayerNorm(h * 2)
        obj.drop = nn.Dropout(0.0)
        obj.head = nn.Linear(h * 2, 1)
        head_sd = torch.load(load_dir / "classifier_head.pt", map_location="cpu", weights_only=True)
        obj.norm.load_state_dict(head_sd["norm"])
        obj.head.load_state_dict(head_sd["head"])
        obj.backbone.to(device).eval()
        obj.norm.to(device).float().eval()
        obj.head.to(device).float().eval()
        return obj, tok, meta


@torch.inference_mode()
def predict_causal_logits(
    model: CausalSlopClassifier,
    tokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_len: int = 768,
    batch_size: int = 8,
) -> np.ndarray:
    """Length-sorted deterministic batched inference returning float32 logits."""
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    encoded = [encode_causal_head_tail(t, tokenizer, max_len=max_len) for t in texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    logits_out = np.zeros(len(encoded), dtype=np.float32)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        seqs = [encoded[i] for i in idxs]
        max_b = max(len(s) for s in seqs)
        B = len(seqs)
        input_ids = torch.full((B, max_b), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_b), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            input_ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[r, : len(s)] = 1

        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                hs = model.backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
            feat = model._pool(hs, attn_mask)
            lg = model.head(model.norm(feat)).squeeze(-1).cpu().numpy()
        else:
            lg = model(input_ids, attn_mask).float().cpu().numpy()

        for r, oi in enumerate(idxs):
            logits_out[oi] = float(lg[r])
    return logits_out
