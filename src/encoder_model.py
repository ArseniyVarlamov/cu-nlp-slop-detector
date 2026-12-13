"""
Long-context Head+Tail Multilingual Transformer Classifier (BAAI/bge-m3 & microsoft/mdeberta-v3-base).

Shared between Kaggle training/scoring jobs and final `predict.py`.
- Concatenates [CLS] + masked MeanPool over token hidden states for full-document signal.
- Head+tail tokenization preserves both opening and closing sections of arbitrarily long documents.
- Deterministic FP32 logit output, supports single GPU, multi-GPU DataParallel, or CPU.
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

RE_MD_STRIP = re.compile(r"^#{1,6}\s+|\*\*|__|^\s*[-*•]\s+|`{1,3}", re.MULTILINE)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def encode_head_tail(
    text: str,
    tokenizer,
    max_len: int = 1024,
    head_ratio: float = 0.67,
) -> List[int]:
    """
    Tokenize arbitrarily long text (even 650k chars) safely into <= max_len tokens
    combining head tokens and tail tokens with proper BOS/EOS special tokens.
    """
    s = text if isinstance(text, str) else ""
    if len(s) > 24000:
        # Fast pre-slice before tokenization so 650k-char documents take <1ms
        s_head = s[:14000]
        s_tail = s[-10000:]
        ids_h = tokenizer.encode(s_head, add_special_tokens=False)
        ids_t = tokenizer.encode(s_tail, add_special_tokens=False)
        body_max = max_len - 2
        n_h = int(body_max * head_ratio)
        n_t = body_max - n_h
        body = ids_h[:n_h] + ids_t[-n_t:]
    else:
        ids = tokenizer.encode(s, add_special_tokens=False)
        body_max = max_len - 2
        if len(ids) <= body_max:
            body = ids
        else:
            n_h = int(body_max * head_ratio)
            n_t = body_max - n_h
            body = ids[:n_h] + ids[-n_t:]

    bos = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    out = []
    if bos is not None:
        out.append(int(bos))
    out.extend(int(x) for x in body)
    if eos is not None:
        out.append(int(eos))
    return out[:max_len]


def augment_text(text: str, rng: random.Random) -> str:
    """Confounder-breaking training augmentation (Markdown stripping + random contiguous span crop)."""
    s = text if isinstance(text, str) else ""
    if len(s) < 200:
        return s
    # 15%: strip Markdown markers so encoder cannot shortcut on formatting
    if rng.random() < 0.15:
        s = RE_MD_STRIP.sub(" ", s)
    # 10%: drop opening paragraph / header
    if rng.random() < 0.10 and "\n\n" in s:
        parts = s.split("\n\n", 1)
        if len(parts[1]) >= 350:
            s = parts[1]
    # 20%: random contiguous span crop for short-text & body robustness
    if rng.random() < 0.20 and len(s) > 1200:
        crop_len = rng.randint(450, min(len(s), 3200))
        start = rng.randint(0, len(s) - crop_len)
        s = s[start : start + crop_len]
    return s


class TextClassificationDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        labels: Optional[Sequence[float]],
        tokenizer,
        max_len: int = 1024,
        train_augment: bool = False,
        seed: int = 42,
    ):
        self.texts = list(texts)
        self.labels = None if labels is None else [float(y) for y in labels]
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.train_augment = train_augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        t = self.texts[idx]
        if self.train_augment:
            t = augment_text(t, self.rng)
        ids = encode_head_tail(t, self.tokenizer, max_len=self.max_len)
        if self.labels is None:
            return ids, idx
        return ids, self.labels[idx]


def make_collate_fn(pad_id: int, is_train: bool = True):
    def collate(batch):
        seqs = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        max_b = max(len(s) for s in seqs)
        # Round up to multiple of 8 for Tensor Core efficiency
        max_b = ((max_b + 7) // 8) * 8
        B = len(seqs)
        input_ids = torch.full((B, max_b), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_b), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[i, : len(s)] = 1
        if is_train:
            return input_ids, attn_mask, torch.tensor(targets, dtype=torch.float32)
        return input_ids, attn_mask, targets
    return collate


class SlopEncoderModel(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.15, gradient_checkpointing: bool = False):
        super().__init__()
        self.model_name = model_name
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        h = int(self.config.hidden_size)
        self.norm = nn.LayerNorm(h * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h * 2, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hs = out.last_hidden_state  # [B, L, H]
        cls = hs[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(hs.dtype)
        mean_pool = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        feat = torch.cat([cls, mean_pool], dim=-1)
        logits = self.head(self.drop(self.norm(feat))).squeeze(-1)
        return logits

    def save_checkpoint(self, save_dir: Path, tokenizer, meta: Dict) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        # Save backbone in fp16 safetensors (~50% smaller, fast load) + head in fp32
        self.backbone.half().save_pretrained(save_dir, safe_serialization=True)
        tokenizer.save_pretrained(save_dir)
        torch.save(
            {"norm": self.norm.float().state_dict(), "head": self.head.float().state_dict()},
            save_dir / "classifier_head.pt",
        )
        (save_dir / "slop_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        self.backbone.float()

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
    ) -> Tuple["SlopEncoderModel", AutoTokenizer, Dict]:
        load_dir = Path(load_dir)
        meta = json.loads((load_dir / "slop_meta.json").read_text())
        tok = AutoTokenizer.from_pretrained(load_dir, use_fast=True)
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.model_name = meta.get("base_model", str(load_dir))
        obj.config = AutoConfig.from_pretrained(load_dir)
        # DeBERTa-v2/v3 can overflow in fp16 on GPUs without native bf16 (e.g. T4)
        eff_dtype = dtype
        if "deberta" in obj.model_name.lower() and dtype == torch.float16:
            eff_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        obj.backbone = AutoModel.from_pretrained(load_dir, dtype=eff_dtype, low_cpu_mem_usage=True)
        h = int(obj.config.hidden_size)
        obj.norm = nn.LayerNorm(h * 2)
        obj.drop = nn.Dropout(0.0)
        obj.head = nn.Linear(h * 2, 1)
        head_sd = torch.load(load_dir / "classifier_head.pt", map_location="cpu", weights_only=True)
        obj.norm.load_state_dict(head_sd["norm"])
        obj.head.load_state_dict(head_sd["head"])
        obj.to(device).eval()
        # Keep norm & head in float32 for deterministic precision
        obj.norm.float()
        obj.head.float()
        return obj, tok, meta


@torch.inference_mode()
def predict_encoder_logits(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_len: int = 1024,
    batch_size: int = 16,
    use_amp: bool = True,
) -> np.ndarray:
    """Length-sorted deterministic batched inference returning float32 logits."""
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    encoded = [encode_head_tail(t, tokenizer, max_len=max_len) for t in texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    logits_out = np.zeros(len(encoded), dtype=np.float32)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    is_deberta = "deberta" in getattr(model, "model_name", "").lower()
    eff_amp = use_amp and device.type == "cuda" and (not is_deberta or amp_dtype == torch.bfloat16)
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

        if eff_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                hs = model.backbone(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            hs = hs.float()
            cls = hs[:, 0, :]
            mask = attn_mask.unsqueeze(-1).float()
            mean_pool = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            feat = torch.cat([cls, mean_pool], dim=-1)
            lg = model.head(model.norm(feat)).squeeze(-1).cpu().numpy()
        else:
            lg = model(input_ids, attn_mask).float().cpu().numpy()

        for r, oi in enumerate(idxs):
            logits_out[oi] = float(lg[r])
    return logits_out
