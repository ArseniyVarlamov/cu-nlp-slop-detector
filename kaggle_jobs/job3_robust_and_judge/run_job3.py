"""
Kaggle GPU Job 3B (Parallel 2xT4, ~7.5 min total!):
  Stage 1 (~3 min, GPU0 + GPU1 in parallel):
    - GPU 0: unsloth/Llama-3.2-3B-Instruct generates 180 robustness docs
    - GPU 1: Qwen/Qwen2.5-3B-Instruct generates 180 robustness docs
    -> Merges into robustness_generated.parquet (~360 docs: 120 para + 120 light-edit + 120 non-web LLM)
  Stage 2 (~2.5 min, GPU0 + GPU1 in parallel):
    - Family 3 Zero-Shot LLM-Judge (Qwen/Qwen2.5-3B-Instruct logit-ratio) sharded 50/50 across GPU 0 & GPU 1
    -> Scores public (4,113) + synth_test (363) + robustness (~360) + nonweb_human (264)
    -> Saves llm_judge_qwen3b.parquet and llm_judge_public_eval.json
  Stage 3 (~1.5 min, 2xT4):
    - Qwen3-1.7B Dual-LM LogProb on robustness + nonweb_human (~624 docs)
    -> Saves syn_rob_logprob_qwen3_17b.parquet
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
WORK = Path("/kaggle/working")

GEN_WORKER = r'''
import gc, json, re, sys, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = sys.argv[1]
JOBS_JSON = Path(sys.argv[2])
OUT_PARQUET = Path(sys.argv[3])
BS = int(sys.argv[4])

PREAMBLE_RE = re.compile(
    r"^(?:(?:Sure|Certainly|Of course|Here is|Here\'s|Below is|Конечно|Вот|Разумеется|Ниже)[^\n]{0,120}:\s*\n+)+",
    re.I,
)
def clean_txt(t: str) -> str:
    t = PREAMBLE_RE.sub("", (t or "").strip()).strip()
    return re.sub(r"\n{3,}", "\n\n", t).strip()

sub = json.loads(JOBS_JSON.read_text(encoding="utf-8"))
t0 = time.time()
print(f"[GEN {MODEL_ID}] {len(sub)} docs, bs={BS}", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0").eval()

prompts = [tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True) for x in sub]
order = sorted(range(len(sub)), key=lambda i: len(prompts[i]))
recs = []
for st in range(0, len(order), BS):
    idxs = order[st:st + BS]
    enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=960)
    enc = {k: v.to("cuda:0") for k, v in enc.items()}
    in_len = enc["input_ids"].shape[1]
    mnew = max(sub[i]["max_new"] for i in idxs)
    with torch.inference_mode():
        gids = model.generate(**enc, max_new_tokens=mnew, do_sample=True, temperature=0.75, top_p=0.92, pad_token_id=tok.pad_token_id)
    for r_i, oi in enumerate(idxs):
        txt = clean_txt(tok.decode(gids[r_i, in_len:], skip_special_tokens=True))
        if len(txt) >= 100:
            it = sub[oi]
            recs.append({
                "id": it["id"], "kind": it["kind"], "orig_id": it["orig_id"],
                "text": txt, "label": it["label"], "orig_generator": it["orig_generator"],
                "editor_model": MODEL_ID, "lang": it["lang"], "content_domain": it["content_domain"],
                "length": len(txt),
            })
    if (st // BS + 1) % 4 == 0 or st + BS >= len(order):
        print(f"  [GEN {MODEL_ID}] {min(st+BS, len(order))}/{len(order)} ok={len(recs)} ({time.time()-t0:.1f}s)", flush=True)

pd.DataFrame(recs).to_parquet(OUT_PARQUET, index=False)
print(f"[GEN {MODEL_ID}] DONE {len(recs)} docs in {time.time()-t0:.1f}s", flush=True)
'''

JUDGE_WORKER = r'''
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
IN_PARQUET = Path(sys.argv[1])
OUT_PARQUET = Path(sys.argv[2])
SHARD = int(sys.argv[3])  # 0 or 1

t0 = time.time()
df = pd.read_parquet(IN_PARQUET)
df = df.iloc[SHARD::2].reset_index(drop=True)
print(f"[JUDGE s{SHARD}] {len(df)} docs with {MODEL_ID}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0").eval()

id0 = tok.encode("0", add_special_tokens=False)[-1]
id1 = tok.encode("1", add_special_tokens=False)[-1]
sys_msg = (
    "You are an expert detector of LLM-generated web text. "
    "Both human and LLM pages frequently have Markdown headings (#, ##), bold text, or lists due to HTML-to-Markdown conversion. "
    "Judge strictly from writing style, predictability, phrasing uniformity, and LLM rewrite patterns in any language. "
    "Reply with a single digit: 1 if LLM-generated/rewritten, 0 if human-written."
)
prompts = []
for s in df["text"].tolist():
    s = s if isinstance(s, str) else ""
    snip = (s[:1100] + "\n...\n" + s[-550:]) if len(s) > 1750 else s
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"Document:\n{snip}\n\nLabel (0=human, 1=LLM):"},
    ]
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
scores = np.zeros(len(prompts), dtype=np.float32)
probs = np.zeros(len(prompts), dtype=np.float32)
bs = 24
for st in range(0, len(order), bs):
    idxs = order[st:st + bs]
    enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=512)
    enc = {k: v.to("cuda:0") for k, v in enc.items()}
    with torch.inference_mode():
        lg = model(**enc, use_cache=False).logits[:, -1, :].float()
        l0, l1 = lg[:, id0], lg[:, id1]
        diff = (l1 - l0).cpu().numpy()
        p1 = torch.softmax(torch.stack([l0, l1], dim=-1), dim=-1)[:, 1].cpu().numpy()
    for r_i, oi in enumerate(idxs):
        scores[oi] = float(diff[r_i])
        probs[oi] = float(p1[r_i])
    if (st // bs + 1) % 35 == 0 or st + bs >= len(order):
        print(f"  [JUDGE s{SHARD}] {min(st+bs, len(order))}/{len(order)} ({time.time()-t0:.1f}s)", flush=True)

df["score"] = scores
df["prob"] = probs
df["pred"] = (probs >= 0.5).astype(int)
df[["id", "source", "score", "prob", "pred"]].to_parquet(OUT_PARQUET, index=False)
print(f"[JUDGE s{SHARD}] DONE in {time.time()-t0:.1f}s", flush=True)
'''


def main() -> None:
    t_all = time.time()
    print("=== JOB 3B: PARALLEL 2xT4 ROBUSTNESS + ZERO-SHOT LLM-JUDGE + LOGPROB ===", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "accelerate"], check=True)

    _found = list(Path("/kaggle/input").rglob("public.parquet"))
    if not _found:
        raise FileNotFoundError("public.parquet not found under /kaggle/input")
    IN_DATA = _found[0].parent
    sys.path.insert(0, str(IN_DATA))

    import pandas as pd
    import torch
    import evaluate as ev
    from logprob_features import extract_pair_features

    pub = pd.read_parquet(IN_DATA / "public.parquet")
    syn = pd.read_parquet(IN_DATA / "synthetic_corpus.parquet")
    syn_te = syn[syn["split"] == "test"].reset_index(drop=True)
    nw_human = pd.read_parquet(IN_DATA / "nonweb_human.parquet")
    if "id" not in nw_human.columns:
        nw_human.insert(0, "id", nw_human["source_id"].astype(str))

    pub_llm = pub[(pub["label"] == 1) & (pub["lang"].isin(["en", "ru"])) & (pub["length"] <= 4500)].sample(n=120, random_state=42)
    pub_hum = pub[(pub["label"] == 0) & (pub["lang"].isin(["en", "ru"])) & (pub["length"] >= 500) & (pub["length"] <= 4500)].sample(n=120, random_state=42)
    nw_sub = nw_human.groupby("content_domain", group_keys=False).apply(lambda g: g.sample(n=min(40, len(g)), random_state=42)).reset_index(drop=True)

    gen_jobs = []
    for _, r in pub_llm.iterrows():
        use_model = "llama" if "qwen" in str(r["generator"]).lower() else "qwen"
        if r["lang"] == "ru":
            p = (
                "Перефразируй приведённый ниже текст на русском языке так, чтобы он звучал максимально естественно и живо, как написанный человеком. "
                "Измени формулировки и структуру предложений, сохрани смысл и примерный объём. Выведи только перефразированный текст.\n\n"
                + r["text"][:2000]
            )
        else:
            p = (
                "Paraphrase the following text in English so that it reads naturally and conversationally, as if written by a human. "
                "Vary sentence structure and wording while keeping the meaning and approximate length. Output only the paraphrased text.\n\n"
                + r["text"][:2000]
            )
        gen_jobs.append({
            "id": f"rob_para_{r['id']}", "kind": "paraphrased_llm", "orig_id": str(r["id"]),
            "label": 1, "orig_generator": str(r["generator"]), "editor": use_model,
            "lang": str(r["lang"]), "content_domain": "web", "prompt": p,
            "max_new": min(260, max(130, int(len(r["text"].split()) * 1.15))),
        })

    for idx, (_, r) in enumerate(pub_hum.iterrows()):
        use_model = "qwen" if idx % 2 == 0 else "llama"
        if r["lang"] == "ru":
            p = (
                "Выполни лёгкую корректорскую правку текста ниже: исправь только опечатки, пунктуацию и явные грамматические ошибки. "
                "НЕ переписывай абзацы и НЕ меняй стиль автора. Выведи только отредактированный текст.\n\n"
                + r["text"][:2000]
            )
        else:
            p = (
                "Perform light copy-editing on the text below: fix only typos, punctuation, and clear grammar errors. "
                "Do NOT rewrite sentences or alter the author's original voice and structure. Output only the edited text.\n\n"
                + r["text"][:2000]
            )
        gen_jobs.append({
            "id": f"rob_edit_{r['id']}", "kind": "human_light_edited", "orig_id": str(r["id"]),
            "label": 0, "orig_generator": "human", "editor": use_model,
            "lang": str(r["lang"]), "content_domain": "web", "prompt": p,
            "max_new": min(260, max(130, int(len(r["text"].split()) * 1.10))),
        })

    for idx, (_, r) in enumerate(nw_sub.iterrows()):
        use_model = "qwen" if idx % 2 == 0 else "llama"
        dom = r["content_domain"]
        tw = max(80, min(240, len(r["text"].split())))
        if r["lang"] == "ru":
            dh = {"forum_qa": "сообщение или ответ на форуме", "scientific": "фрагмент научной статьи", "code_in_text": "технический пост с фрагментом кода"}[dom]
            p = f"Напиши {dh} на русском языке на ту же тему, что и текст ниже (около {tw} слов). Выведи только текст без комментариев.\n\n{r['text'][:1800]}"
        else:
            dh = {"forum_qa": "a forum/Q&A post", "scientific": "a scientific paper title and abstract", "code_in_text": "a technical Q&A post including code"}[dom]
            p = f"Write {dh} in English on the same topic as the text below (about {tw} words). Output only the text without commentary.\n\n{r['text'][:1800]}"
        gen_jobs.append({
            "id": f"rob_nw_llm_{dom}_{r['source_id']}", "kind": f"nonweb_{dom}", "orig_id": str(r["id"]),
            "label": 1, "orig_generator": use_model, "editor": use_model,
            "lang": str(r["lang"]), "content_domain": dom, "prompt": p,
            "max_new": min(250, max(130, int(tw * 1.25))),
        })

    llama_jobs = [x for x in gen_jobs if x["editor"] == "llama"]
    qwen_jobs = [x for x in gen_jobs if x["editor"] == "qwen"]
    (WORK / "jobs_llama.json").write_text(json.dumps(llama_jobs, ensure_ascii=False), encoding="utf-8")
    (WORK / "jobs_qwen.json").write_text(json.dumps(qwen_jobs, ensure_ascii=False), encoding="utf-8")
    (WORK / "gen_worker.py").write_text(GEN_WORKER, encoding="utf-8")

    # Stage 1: PARALLEL generation on GPU 0 (Llama-3.2-3B) + GPU 1 (Qwen2.5-3B)
    p0 = subprocess.Popen(
        [sys.executable, str(WORK / "gen_worker.py"), "unsloth/Llama-3.2-3B-Instruct", str(WORK / "jobs_llama.json"), str(WORK / "rob_llama.parquet"), "16"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    p1 = subprocess.Popen(
        [sys.executable, str(WORK / "gen_worker.py"), "Qwen/Qwen2.5-3B-Instruct", str(WORK / "jobs_qwen.json"), str(WORK / "rob_qwen.parquet"), "16"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
    )
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Stage 1 failed: rc0={rc0} rc1={rc1}")

    rob_df = pd.concat([pd.read_parquet(WORK / "rob_llama.parquet"), pd.read_parquet(WORK / "rob_qwen.parquet")], ignore_index=True)
    rob_df.to_parquet(WORK / "robustness_generated.parquet", index=False)
    print(f"Stage 1 DONE: robustness_generated.parquet {rob_df.shape} ({time.time()-t_all:.1f}s)", flush=True)

    # Stage 2: PARALLEL Zero-Shot LLM-Judge (Qwen/Qwen2.5-3B-Instruct) sharded 50/50 across GPU 0 & GPU 1!
    judge_in = pd.concat([
        pub[["id", "text"]].assign(source="public"),
        syn_te[["id", "text"]].assign(source="synth_test"),
        rob_df[["id", "text"]].assign(source="robustness"),
        nw_human[["id", "text"]].assign(source="nonweb_human"),
    ], ignore_index=True).drop_duplicates(subset=["id"]).reset_index(drop=True)
    judge_in.to_parquet(WORK / "judge_in.parquet", index=False)
    (WORK / "judge_worker.py").write_text(JUDGE_WORKER, encoding="utf-8")

    j0 = subprocess.Popen(
        [sys.executable, str(WORK / "judge_worker.py"), str(WORK / "judge_in.parquet"), str(WORK / "judge_s0.parquet"), "0"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    j1 = subprocess.Popen(
        [sys.executable, str(WORK / "judge_worker.py"), str(WORK / "judge_in.parquet"), str(WORK / "judge_s1.parquet"), "1"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
    )
    jrc0, jrc1 = j0.wait(), j1.wait()
    if jrc0 != 0 or jrc1 != 0:
        raise RuntimeError(f"Stage 2 failed: jrc0={jrc0} jrc1={jrc1}")

    judge_out = pd.concat([pd.read_parquet(WORK / "judge_s0.parquet"), pd.read_parquet(WORK / "judge_s1.parquet")], ignore_index=True)
    judge_out.to_parquet(WORK / "llm_judge_qwen.parquet", index=False)
    pub_j = judge_out[judge_out["source"] == "public"][["id", "score", "pred"]]
    r_j = ev.evaluate(pub, pub_j, n_boot=0)
    print("=== ZERO-SHOT LLM-JUDGE (Qwen2.5-3B) ON PUBLIC.PARQUET ===", flush=True)
    print(json.dumps({k: v for k, v in r_j.items() if not k.startswith("by_")}, indent=2), flush=True)
    (WORK / "llm_judge_public_eval.json").write_text(json.dumps(r_j, indent=2, ensure_ascii=False))
    for tmpf in ["judge_in.parquet", "judge_s0.parquet", "judge_s1.parquet", "rob_llama.parquet", "rob_qwen.parquet", "jobs_llama.json", "jobs_qwen.json"]:
        (WORK / tmpf).unlink(missing_ok=True)
    print(f"Stage 2 DONE ({time.time()-t_all:.1f}s)", flush=True)

    # Stage 3: Qwen3-1.7B Dual-LM LogProb on robustness + nonweb_human (~1.5 min!)
    lp_in = pd.concat([
        rob_df[["id", "text"]].assign(source="robustness"),
        nw_human[["id", "text"]].assign(source="nonweb_human"),
    ], ignore_index=True).drop_duplicates(subset=["id"]).reset_index(drop=True)
    lp_out = extract_pair_features(
        lp_in["text"].tolist(),
        observer_name="Qwen/Qwen3-1.7B-Base",
        performer_name="Qwen/Qwen3-1.7B",
        prefix="qwen3_17b",
        max_len=512,
        max_tokens_per_batch=1536,
        dtype=torch.float16,
        verbose=True,
    )
    lp_out.insert(0, "id", lp_in["id"].values)
    lp_out.insert(1, "source", lp_in["source"].values)
    lp_out.to_parquet(WORK / "syn_rob_logprob_qwen3_17b.parquet", index=False)
    print(f"=== JOB 3B COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
