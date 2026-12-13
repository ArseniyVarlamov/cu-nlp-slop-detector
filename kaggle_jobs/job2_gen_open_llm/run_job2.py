import base64, gc, gzip, json, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("=== JOB 2: OPEN-WEIGHTS MULTI-FAMILY SYNTHETIC GENERATION (2xT4) ===", flush=True)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "accelerate"], check=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path("/kaggle/working")
ITEMS = [json.loads(line) for line in open(Path("/kaggle/input/cu-nlp-slop-data/open_gen_prompts.jsonl"), encoding="utf-8") if line.strip()]
print("Loaded prompt items:", len(ITEMS), flush=True)

PREAMBLE_RE = re.compile(
    r"^(?:(?:Sure|Certainly|Of course|Here is|Here\'s|Below is|Конечно|Вот|Разумеется|Ниже представлен)[^\n]{0,120}:\s*\n+)+",
    re.I,
)

def clean_gen(txt: str, style: str) -> str:
    txt = (txt or "").strip()
    txt = PREAMBLE_RE.sub("", txt).strip()
    if txt.startswith("```") and txt.endswith("```"):
        ls = txt.splitlines()
        if len(ls) >= 3:
            txt = "\n".join(ls[1:-1]).strip()
    if style == "plain":
        txt = re.sub(r"(?m)^#{1,6}\s+", "", txt)
        txt = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", txt)
        txt = re.sub(r"(?m)^\s*[-*•]\s+", "", txt)
    return re.sub(r"\n{3,}", "\n\n", txt).strip()

MODEL_ORDER = [
    ("llama-3.2-3b-instruct", "unsloth/Llama-3.2-3B-Instruct", 12, "sdpa"),
    ("gemma-2-2b-it", "unsloth/gemma-2-2b-it", 10, "eager"),
    ("qwen25-7b-instruct", "Qwen/Qwen2.5-7B-Instruct", 8, "sdpa"),
    ("gigachat3-10b-a1.8b", "ai-sage/GigaChat3-10B-A1.8B-bf16", 6, "eager"),
]

all_out = []
summary = {}

for gname, mid, bs, attn_impl in MODEL_ORDER:
    sub = [x for x in ITEMS if x["generator"] == gname]
    print(f"\n========== GENERATING {gname} ({mid}): {len(sub)} docs (bs={bs}) ==========", flush=True)
    t0 = time.time()
    out_file = WORK / f"synth_open_{gname}.jsonl"
    model = None
    try:
        tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

        kwargs = dict(dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
        if attn_impl:
            kwargs["attn_implementation"] = attn_impl
        model = AutoModelForCausalLM.from_pretrained(mid, **kwargs).eval()

        # Format chat prompts cleanly
        formatted = []
        for it in sub:
            msgs = [{"role": "user", "content": it["prompt"]}]
            try:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                p_str = f"User: {it['prompt']}\nAssistant:"
            formatted.append(p_str)

        # Sort by prompt length for efficient batching
        order = sorted(range(len(sub)), key=lambda i: len(formatted[i]))
        ok_cnt = 0
        with open(out_file, "w", encoding="utf-8") as fout:
            for start in range(0, len(order), bs):
                idxs = order[start:start + bs]
                batch_prompts = [formatted[i] for i in idxs]
                enc = tok(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                in_len = enc["input_ids"].shape[1]
                max_new = min(650, max(260, max(int(sub[i]["target_words"] * 1.65) for i in idxs)))
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=0.75,
                        top_p=0.92,
                        pad_token_id=tok.pad_token_id,
                    )
                for r, orig_i in enumerate(idxs):
                    new_toks = gen_ids[r, in_len:]
                    raw_txt = tok.decode(new_toks, skip_special_tokens=True)
                    it = sub[orig_i]
                    cleaned = clean_gen(raw_txt, it["format_style"])
                    if len(cleaned) >= 200:
                        rec = {
                            "id": it["id"],
                            "source_id": it["source_id"],
                            "text": cleaned,
                            "label": 1,
                            "generator": it["generator"],
                            "generator_family": it["generator_family"],
                            "generator_model_id": it["generator_model_id"],
                            "gen_type": it["gen_type"],
                            "lang": it["lang"],
                            "format_style": it["format_style"],
                            "length": len(cleaned),
                            "url": it["url"],
                            "domain": it["domain"],
                            "source_kind": "open_weights_kaggle",
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_out.append(rec)
                        ok_cnt += 1
                if (start // bs + 1) % 5 == 0 or start + bs >= len(order):
                    print(f"  [{gname}] {min(start+bs, len(order))}/{len(order)} | ok={ok_cnt} | {time.time()-t0:.1f}s", flush=True)
        summary[gname] = {"ok": ok_cnt, "total": len(sub), "elapsed_s": time.time() - t0}
    except Exception as e:
        print(f"ERROR on {gname}: {e}", flush=True)
        traceback.print_exc()
        summary[gname] = {"error": str(e)}
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hf_cache = Path.home() / ".cache/huggingface/hub"
        if hf_cache.exists():
            shutil.rmtree(hf_cache, ignore_errors=True)

with open(WORK / "synth_open_all.jsonl", "w", encoding="utf-8") as f:
    for r in all_out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
(WORK / "job2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("\n=== JOB 2 FINISHED! Total generated:", len(all_out), "===", flush=True)
