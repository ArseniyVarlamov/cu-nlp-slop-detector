"""
Kaggle GPU Job 4 (Revised): Parallel 2xT4 Sharded Fine-Tuning of BAAI/bge-m3 (568M XLM-R-large).

Why sharded across BOTH T4 GPUs:
  - Proven zero-NaN on T4 FP16 (SYNTH_TEST AP=0.9946, LOFO-llama ROC=0.9803).
  - Running both GPUs in parallel finishes ALL 3 protocols in ~32-36 minutes total:
      * GPU 0 (Shard 0): SYNTH (2 ep) + LOFO(deepseek) + CV fold 0 + CV fold 1 + CC/rob scoring
      * GPU 1 (Shard 1): LOFO(qwen, llama, mistral) + CV fold 2 + CC/rob scoring
  - Saves 3 clean single-file .tar checkpoints (<1.2 GB each) for fast download & hosting.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
WORK = Path("/kaggle/working")

WORKER_CODE = r'''
import gc, json, os, random, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SHARD = int(sys.argv[1])  # 0 or 1
MODEL_NAME = "BAAI/bge-m3"
SHORT_NAME = "bge_m3"
MAX_LEN = 512
LR = 2.0e-5
EPOCHS = 2
BS_TRAIN = 4
GRAD_ACCUM = 4

WORK = Path("/kaggle/working")
_found = list(Path("/kaggle/input").rglob("public.parquet"))
if not _found:
    raise FileNotFoundError(f"public.parquet not found in /kaggle/input")
IN_DATA = _found[0].parent
OUT = WORK / f"out_{SHORT_NAME}_s{SHARD}"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0")
RE_MD_STRIP = re.compile(r"^#{1,6}\s+|\*\*|__|^\s*[-*•]\s+|`{1,3}", re.MULTILINE)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def encode_head_tail(text, tok, max_len=512, head_ratio=0.67):
    s = text if isinstance(text, str) else ""
    if len(s) > 24000:
        ids_h = tok.encode(s[:14000], add_special_tokens=False)
        ids_t = tok.encode(s[-10000:], add_special_tokens=False)
        bmax = max_len - 2
        nh = int(bmax * head_ratio)
        body = ids_h[:nh] + ids_t[-(bmax - nh):]
    else:
        ids = tok.encode(s, add_special_tokens=False)
        bmax = max_len - 2
        if len(ids) <= bmax:
            body = ids
        else:
            nh = int(bmax * head_ratio)
            body = ids[:nh] + ids[-(bmax - nh):]
    bos = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    eos = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    out = ([] if bos is None else [int(bos)]) + [int(x) for x in body] + ([] if eos is None else [int(eos)])
    return out[:max_len]

def augment_text(text, rng):
    s = text if isinstance(text, str) else ""
    if len(s) < 200: return s
    if rng.random() < 0.15: s = RE_MD_STRIP.sub(" ", s)
    if rng.random() < 0.10 and "\n\n" in s:
        p = s.split("\n\n", 1)
        if len(p[1]) >= 350: s = p[1]
    if rng.random() < 0.20 and len(s) > 1200:
        cl = rng.randint(450, min(len(s), 3200))
        st = rng.randint(0, len(s) - cl)
        s = s[st:st + cl]
    return s

class TextDS(Dataset):
    def __init__(self, texts, labels, tok, max_len, augment=False, seed=42):
        self.texts = list(texts); self.labels = [float(y) for y in labels]
        self.tok = tok; self.max_len = max_len; self.augment = augment; self.rng = random.Random(seed)
        self.lengths = [min(max_len, max(16, len(t) // 4)) for t in self.texts]
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        t = augment_text(self.texts[i], self.rng) if self.augment else self.texts[i]
        return encode_head_tail(t, self.tok, self.max_len), self.labels[i]

class BucketBatchSampler:
    def __init__(self, lengths, batch_size, seed=42):
        self.lengths = list(lengths); self.batch_size = batch_size; self.seed = seed; self.epoch = 0
    def __len__(self): return (len(self.lengths) + self.batch_size - 1) // self.batch_size
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 997); self.epoch += 1
        noisy = [(self.lengths[i] + rng.uniform(-40, 40), i) for i in range(len(self.lengths))]
        noisy.sort(key=lambda x: x[0])
        order = [i for _, i in noisy]
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        for b in batches: yield b

def make_collate(pad_id):
    def fn(batch):
        seqs = [b[0] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        mb = ((max(len(s) for s in seqs) + 7) // 8) * 8
        ids = torch.full((len(seqs), mb), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), mb), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
        return ids, mask, ys
    return fn

class SlopEncoder(nn.Module):
    def __init__(self, model_name, dropout=0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        self.backbone.gradient_checkpointing_enable()
        h = int(self.config.hidden_size)
        self.norm = nn.LayerNorm(h * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h * 2, 1)
    def forward(self, input_ids, attention_mask):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = hs[:, 0, :]
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        mp = (hs * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.head(self.drop(self.norm(torch.cat([cls, mp], dim=-1).float()))).squeeze(-1)
    def save_ckpt(self, save_dir, tok, meta):
        save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.half().save_pretrained(save_dir, safe_serialization=True)
        tok.save_pretrained(save_dir)
        torch.save({"norm": self.norm.float().state_dict(), "head": self.head.float().state_dict()}, save_dir / "classifier_head.pt")
        (save_dir / "slop_meta.json").write_text(json.dumps(meta, indent=2))
        self.backbone.float()

@torch.inference_mode()
def predict_logits(model, tok, texts, max_len=512, bs=32):
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    enc_all = [encode_head_tail(t, tok, max_len) for t in texts]
    order = sorted(range(len(enc_all)), key=lambda i: len(enc_all[i]))
    out = np.zeros(len(enc_all), dtype=np.float32)
    for st in range(0, len(order), bs):
        idxs = order[st:st + bs]
        seqs = [enc_all[i] for i in idxs]
        mb = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mb), pad_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros((len(seqs), mb), dtype=torch.long, device=DEVICE)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            mask[r, :len(s)] = 1
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hs = model.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        hs = hs.float()
        cls = hs[:, 0, :]
        m = mask.unsqueeze(-1).float()
        mp = (hs * m).sum(1) / m.sum(1).clamp_min(1.0)
        lg = model.head(model.norm(torch.cat([cls, mp], dim=-1))).squeeze(-1).cpu().numpy()
        for r, oi in enumerate(idxs): out[oi] = float(lg[r])
    return out

def train_one(tr_texts, tr_y, va_texts, va_y, tok, epochs, seed, save_dir=None, tag=""):
    set_seed(seed); t0 = time.time()
    model = SlopEncoder(MODEL_NAME, dropout=0.15).to(DEVICE)
    pos, neg = float(np.sum(tr_y == 1)), float(np.sum(tr_y == 0))
    pw = torch.tensor([min(3.5, max(1.0, neg / max(pos, 1.0)))], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ds = TextDS(tr_texts, tr_y, tok, MAX_LEN, augment=True, seed=seed)
    dl = DataLoader(ds, batch_sampler=BucketBatchSampler(ds.lengths, BS_TRAIN, seed=seed), collate_fn=make_collate(pad_id), num_workers=2, pin_memory=True)
    opt = torch.optim.AdamW([
        {"params": list(model.backbone.parameters()), "lr": LR, "weight_decay": 0.02},
        {"params": list(model.norm.parameters()) + list(model.head.parameters()), "lr": LR * 6.0, "weight_decay": 0.01},
    ])
    total_steps = max(1, (len(dl) * epochs) // GRAD_ACCUM)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0)

    best_ap, best_va, best_state = -1.0, None, None
    for ep in range(epochs):
        model.train(); opt.zero_grad(); tr_loss = 0.0
        for step, (ids, mask, ys) in enumerate(dl):
            ids, mask, ys = ids.to(DEVICE), mask.to(DEVICE), ys.to(DEVICE)
            ys_s = ys * 0.98 + 0.01
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(ids, mask)
                loss = loss_fn(lg.float(), ys_s) / GRAD_ACCUM
            scaler.scale(loss).backward()
            tr_loss += float(loss.item()) * GRAD_ACCUM
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= prev_scale:
                    sched.step()
                opt.zero_grad()
        va_lg = predict_logits(model, tok, va_texts, MAX_LEN, bs=32)
        ap = float(average_precision_score(va_y, va_lg))
        roc = float(roc_auc_score(va_y, va_lg))
        print(f"  [bge_m3-s{SHARD} {tag}] ep {ep+1}/{epochs} loss={tr_loss/len(dl):.4f} val_AP={ap:.4f} val_ROC={roc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ap > best_ap:
            best_ap, best_va = ap, va_lg.copy()
            if save_dir is not None:
                model.save_ckpt(save_dir, tok, {"base_model": MODEL_NAME, "max_len": MAX_LEN, "val_ap": ap, "val_roc": roc})
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return model, best_va

tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
pub = pd.read_parquet(IN_DATA / "public.parquet")
syn = pd.read_parquet(IN_DATA / "synthetic_corpus.parquet")
cc = pd.read_parquet(IN_DATA / "cc_2018_2026.parquet")
rob = pd.read_parquet(IN_DATA / "robustness_generated.parquet") if (IN_DATA / "robustness_generated.parquet").exists() else pd.DataFrame()
nwh = pd.read_parquet(IN_DATA / "nonweb_human.parquet") if (IN_DATA / "nonweb_human.parquet").exists() else pd.DataFrame()
cc_sub = cc.groupby(["year", "lang"], group_keys=False).apply(lambda g: g.sample(n=min(500, len(g)), random_state=42)).reset_index(drop=True)

def get_family(g):
    gl = str(g).lower()
    if "deepseek" in gl: return "deepseek"
    if "qwen" in gl: return "qwen"
    if "llama" in gl: return "llama"
    if "mistral" in gl: return "mistral"
    return "human"
pub["family"] = pub["generator"].map(get_family)
hum_idx = np.where(pub["label"].values == 0)[0]
hum_folds = np.array_split(np.random.default_rng(42).permutation(hum_idx), 4)
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv_splits = list(skf.split(pub, pub["label"].values))

if SHARD == 0:
    tr_s, va_s, te_s = syn[syn["split"] == "train"], syn[syn["split"] == "val"], syn[syn["split"] == "test"]
    m_s, va_lg = train_one(tr_s["text"].tolist(), tr_s["label"].values, va_s["text"].tolist(), va_s["label"].values, tok, epochs=EPOCHS, seed=42, tag="SYNTH")
    te_lg = predict_logits(m_s, tok, te_s["text"].tolist(), MAX_LEN, bs=32)
    pub_zs = predict_logits(m_s, tok, pub["text"].tolist(), MAX_LEN, bs=32)
    pd.DataFrame({"id": te_s["id"].values, "logit": te_lg}).to_parquet(OUT / "synth_test_logits.parquet", index=False)
    pd.DataFrame({"id": va_s["id"].values, "logit": va_lg}).to_parquet(OUT / "synth_val_logits.parquet", index=False)
    pd.DataFrame({"id": pub["id"].values, "logit": pub_zs}).to_parquet(OUT / "public_zs_from_synth_logits.parquet", index=False)
    print(f"[bge_m3] SYNTH_TEST AP={average_precision_score(te_s['label'], te_lg):.4f} | ZS->PUB AP={average_precision_score(pub['label'], pub_zs):.4f} ROC={roc_auc_score(pub['label'], pub_zs):.4f}", flush=True)
    del m_s; gc.collect(); torch.cuda.empty_cache()

my_fams = [("deepseek", 0)] if SHARD == 0 else [("qwen", 1), ("llama", 2), ("mistral", 3)]
lofo_rows = []
for fam, fi in my_fams:
    va_h = hum_folds[fi]
    tr_h = np.concatenate([hum_folds[j] for j in range(4) if j != fi])
    fam_idx = np.where(pub["family"].values == fam)[0]
    oth_idx = np.where((pub["label"].values == 1) & (pub["family"].values != fam))[0]
    tr_pub, va_pub = np.concatenate([tr_h, oth_idx]), np.concatenate([va_h, fam_idx])
    syn_clean = syn[~syn["generator_family"].str.lower().str.contains(fam, na=False)]
    tr_txts = pub["text"].iloc[tr_pub].tolist() + syn_clean["text"].tolist()
    tr_ys = np.concatenate([pub["label"].iloc[tr_pub].values, syn_clean["label"].values])
    m_f, va_lg = train_one(tr_txts, tr_ys, pub["text"].iloc[va_pub].tolist(), pub["label"].iloc[va_pub].values, tok, epochs=EPOCHS, seed=100 + fi, tag=f"LOFO-{fam}")
    for io, lv in zip(va_pub, va_lg):
        lofo_rows.append({"family_heldout": fam, "id": str(pub["id"].iloc[io]), "label": int(pub["label"].iloc[io]), "generator": str(pub["generator"].iloc[io]), "logit": float(lv)})
    del m_f; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(lofo_rows).to_parquet(OUT / f"lofo_s{SHARD}.parquet", index=False)

my_folds = [0, 1] if SHARD == 0 else [2]
for fi in my_folds:
    tr_i, va_i = cv_splits[fi]
    tr_txts = pub["text"].iloc[tr_i].tolist() + syn["text"].tolist()
    tr_ys = np.concatenate([pub["label"].iloc[tr_i].values, syn["label"].values])
    ckpt_dir = WORK / "weights" / f"bge_m3_fold{fi}"
    m_cv, va_lg = train_one(tr_txts, tr_ys, pub["text"].iloc[va_i].tolist(), pub["label"].iloc[va_i].values, tok, epochs=EPOCHS, seed=200 + fi, save_dir=ckpt_dir, tag=f"CV-f{fi}")
    pd.DataFrame({"id": pub["id"].iloc[va_i].values, "logit": va_lg}).to_parquet(OUT / f"oof_fold{fi}.parquet", index=False)
    pd.DataFrame({"id": cc_sub["id"].values, "logit": predict_logits(m_cv, tok, cc_sub["text"].tolist(), MAX_LEN, bs=48)}).to_parquet(OUT / f"cc_fold{fi}.parquet", index=False)
    if len(rob):
        pd.DataFrame({"id": rob["id"].values, "logit": predict_logits(m_cv, tok, rob["text"].tolist(), MAX_LEN, bs=48)}).to_parquet(OUT / f"rob_fold{fi}.parquet", index=False)
    if len(nwh):
        pd.DataFrame({"id": nwh["id"].values, "logit": predict_logits(m_cv, tok, nwh["text"].tolist(), MAX_LEN, bs=48)}).to_parquet(OUT / f"nwh_fold{fi}.parquet", index=False)
    del m_cv; gc.collect(); torch.cuda.empty_cache()

print(f"=== bge_m3 shard {SHARD} COMPLETE ===", flush=True)
'''


def main():
    print("=== JOB 4: SHARDED 2xT4 BAAI/bge-m3 FINE-TUNING ===", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "accelerate"], check=True)
    worker_py = WORK / "bge_worker.py"
    worker_py.write_text(WORKER_CODE)

    p0 = subprocess.Popen([sys.executable, str(worker_py), "0"], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    p1 = subprocess.Popen([sys.executable, str(worker_py), "1"], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
    rc0, rc1 = p0.wait(), p1.wait()
    print(f"=== JOB 4 FINISHED: shard0 rc={rc0}, shard1 rc={rc1} ===", flush=True)
    if rc0 != 0 or rc1 != 0:
        sys.exit(1)

    wroot = WORK / "weights"
    if wroot.exists():
        for d in sorted(wroot.iterdir()):
            if d.is_dir():
                tpath = WORK / f"ckpt_{d.name}.tar"
                with tarfile.open(tpath, "w") as tf:
                    tf.add(d, arcname=d.name)
                print(f"Packed {tpath.name}: {tpath.stat().st_size / 1e6:.1f} MB", flush=True)
        shutil.rmtree(wroot, ignore_errors=True)


if __name__ == "__main__":
    main()
