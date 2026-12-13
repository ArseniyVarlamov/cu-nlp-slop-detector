"""
Multi-family, confounder-controlled synthetic dataset & robustness generator via OpenRouter API.

Generates:
  1. Synthetic paired LLM documents (EN + RU, 4 generation types: rewrite, from_topic, continuation, summary;
     matched length and matched plain/markdown formatting style) using hosted API models across multiple families:
       - nvidia/nemotron-3.5-lightning:free
       - nvidia/nemotron-3-ultra-550b-a55b:free
       - liquid/lfm-3-1.7b:free
       - recursive/flint-v1.1:free
  2. Robustness sets:
       - Paraphrasing attack on LLM texts (from held-out generators)
       - Borderline human-text lightly copy-edited by LLM
       - Non-web LLM pairs (forum_qa, scientific, code_in_text)

Resume-safe append-JSONL with multi-key rotation and 429 backoff.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def load_openrouter_keys() -> List[str]:
    env_path = Path(os.path.expanduser("~/.config/openrouter/env"))
    keys: List[str] = []
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEYS="):
                keys.extend([k.strip() for k in line.split("=", 1)[1].split(",") if k.strip()])
            elif line.startswith("OPENROUTER_API_KEY="):
                k = line.split("=", 1)[1].strip()
                if k:
                    keys.append(k)
    # Deduplicate preserving order
    seen, uniq = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            uniq.append(k)
    if not uniq:
        raise RuntimeError("No OpenRouter keys found in ~/.config/openrouter/env")
    return uniq


class KeyPool:
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.lock = threading.Lock()
        self.idx = 0

    def next_key(self) -> str:
        with self.lock:
            k = self.keys[self.idx % len(self.keys)]
            self.idx += 1
            return k


MODEL_CONFIGS = {
    "nemotron-3.5-lightning": {
        "model": "nvidia/nemotron-3.5-lightning:free",
        "family": "nvidia-nemotron",
        "extra": {"reasoning": {"effort": "none"}},
        "max_tokens": 1800,
    },
    "nemotron-3-ultra-550b": {
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "family": "nvidia-nemotron",
        "extra": {"reasoning": {"effort": "low"}},
        "max_tokens": 2400,
    },
    "liquid-lfm-3-1.7b": {
        "model": "liquid/lfm-3-1.7b:free",
        "family": "liquid-lfm",
        "extra": {},
        "max_tokens": 1800,
    },
    "recursive-flint-v1.1": {
        "model": "recursive/flint-v1.1:free",
        "family": "recursive-flint",
        "extra": {},
        "max_tokens": 2200,
    },
}

PREAMBLE_RE = re.compile(
    r"^(?:(?:Sure|Certainly|Of course|Here is|Here's|Below is|Конечно|Вот|Разумеется|Ниже представлен)[^\n]{0,120}:\s*\n+)+",
    re.I,
)


def clean_generation(txt: str, format_style: str) -> str:
    txt = (txt or "").strip()
    txt = PREAMBLE_RE.sub("", txt).strip()
    # Remove wrapping quotes or fenced blocks if the whole reply is wrapped
    if txt.startswith("```") and txt.endswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 3:
            txt = "\n".join(lines[1:-1]).strip()
    if format_style == "plain":
        # Enforce confounder parity on plain-style samples
        txt = re.sub(r"(?m)^#{1,6}\s+", "", txt)
        txt = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", txt)
        txt = re.sub(r"(?m)^\s*[-*•]\s+", "", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def build_prompt(row: Dict, gen_type: str, target_words: int) -> str:
    lang = row["lang"]
    style = row.get("format_style", "plain")
    src = row["text"][:4500]
    first_line = next((ln.strip().lstrip("# ").strip() for ln in src.splitlines() if len(ln.strip()) >= 12), src[:120])
    # Extract ~25% opening for continuation
    words = src.split()
    prefix_cut = max(25, min(90, len(words) // 4))
    opening = " ".join(words[:prefix_cut])

    if lang == "ru":
        style_rule = (
            "Используй естественную веб-разметку Markdown (заголовки #/##, абзацы, при необходимости жирный текст или списки)."
            if style == "markdown"
            else "Пиши ТОЛЬКО обычным текстом с абзацами. НЕ используй Markdown-заголовки (#), жирный шрифт (**), маркированные списки или вводные фразы."
        )
        if gen_type == "rewrite":
            return (
                f"Перепиши приведённую ниже веб-страницу своими словами на русском языке, сохранив тему и ключевые факты. "
                f"Объём: примерно {target_words} слов. {style_rule} Выведи только сам текст статьи без пояснений.\n\n"
                f"Исходный текст:\n{src}"
            )
        if gen_type == "from_topic":
            return (
                f"Напиши самостоятельную информационную веб-статью на русском языке на ту же тему, что и заголовок/фрагмент ниже: "
                f"«{first_line[:180]}». Объём: примерно {target_words} слов. {style_rule} Выведи только текст статьи без комментариев."
            )
        if gen_type == "continuation":
            return (
                f"Ниже дано начало веб-статьи. Напиши её естественное продолжение на русском языке (НЕ повторяй данное начало, пиши сразу продолжение). "
                f"Объём продолжения: примерно {target_words} слов. {style_rule} Выведи только текст продолжения.\n\n"
                f"Начало статьи:\n{opening}"
            )
        # summary
        return (
            f"Напиши подробный связный пересказ (изложение) приведённого ниже текста на русском языке. "
            f"Объём: примерно {target_words} слов. {style_rule} Выведи только сам пересказ без вводных слов.\n\n"
            f"Исходный текст:\n{src}"
        )
    else:
        style_rule = (
            "Use natural web-article Markdown formatting (headings #/##, paragraphs, occasional bold or lists)."
            if style == "markdown"
            else "Write ONLY plain prose paragraphs. Do NOT use Markdown headings (#), bold (**), bullet lists, or meta-commentary."
        )
        if gen_type == "rewrite":
            return (
                f"Rewrite the following web page in your own words in English, preserving the topic and key facts. "
                f"Target length: about {target_words} words. {style_rule} Output only the rewritten article text.\n\n"
                f"Source text:\n{src}"
            )
        if gen_type == "from_topic":
            return (
                f"Write an informative standalone web article in English on the same topic as this title/excerpt: "
                f"\"{first_line[:180]}\". Target length: about {target_words} words. {style_rule} Output only the article text."
            )
        if gen_type == "continuation":
            return (
                f"Below is the opening of a web article. Write a natural continuation in English (do NOT repeat the opening; output only the continuation). "
                f"Target length: about {target_words} words. {style_rule}\n\n"
                f"Opening:\n{opening}"
            )
        return (
            f"Write a thorough, self-contained retelling/summary of the following web page in English. "
            f"Target length: about {target_words} words. {style_rule} Output only the summary text.\n\n"
            f"Source text:\n{src}"
        )


def call_openrouter(pool: KeyPool, model_key: str, prompt: str, temperature: float = 0.75, retries: int = 6) -> Optional[str]:
    cfg = MODEL_CONFIGS[model_key]
    for att in range(retries):
        key = pool.next_key()
        payload = {
            "model": cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": cfg["max_tokens"],
            "temperature": temperature,
            **cfg["extra"],
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://cu.ru/nlp-research",
                "X-Title": "CU NLP Detector Study",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
                msg = d["choices"][0]["message"]
                txt = (msg.get("content") or "").strip()
                if txt:
                    return txt
                # Empty content (reasoning ate tokens) -> retry
                time.sleep(1.5)
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 2.0 * (att + 1)) + random.random() * 2.0)
            else:
                return None
        except Exception:
            time.sleep(2.0 * (att + 1))
    return None


def run_synthetic_generation(args) -> None:
    keys = load_openrouter_keys()
    pool = KeyPool(keys)
    df_h = pd.read_parquet(DATA / "human_pre2022.parquet")
    out_jsonl = DATA / "synth_openrouter.jsonl"

    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    rng = random.Random(42)
    gen_types = ["rewrite", "from_topic", "continuation", "summary"]

    # Assign OpenRouter tasks across the first 800 human docs (400 EN + 400 RU -> 2 gens per doc = 1,600 API texts)
    # Wait: assign 1 primary API generator per doc across ALL 1,200 docs so every human doc has clean paired LLM doc(s)!
    # Models: nemotron-3.5-lightning (450), nemotron-3-ultra-550b (350), liquid-lfm-3-1.7b (350), recursive-flint-v1.1 (250)
    plan_models = (
        ["nemotron-3.5-lightning"] * 450
        + ["nemotron-3-ultra-550b"] * 350
        + ["liquid-lfm-3-1.7b"] * 350
        + ["recursive-flint-v1.1"] * 250
    )
    df_sub = df_h.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_use = min(len(df_sub), len(plan_models), args.limit)

    tasks = []
    for i in range(n_use):
        row = df_sub.iloc[i].to_dict()
        mkey = plan_models[i]
        gtype = gen_types[i % 4]
        rec_id = f"syn_or_{mkey}_{gtype}_{row['source_id']}"
        if rec_id in done_ids:
            continue
        src_words = len(row["text"].split())
        tw = max(70, min(650, int(src_words * rng.uniform(0.85, 1.15))))
        tasks.append((rec_id, row, mkey, gtype, tw))

    print(f"OpenRouter synthetic tasks to run: {len(tasks)} (already done: {len(done_ids)}, keys={len(keys)})", flush=True)
    write_lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}
    t0 = time.time()

    def worker(item):
        rec_id, row, mkey, gtype, tw = item
        prompt = build_prompt(row, gtype, tw)
        raw = call_openrouter(pool, mkey, prompt, temperature=0.75)
        if not raw:
            with write_lock:
                stats["fail"] += 1
            return
        cleaned = clean_generation(raw, row["format_style"])
        if len(cleaned) < 200:
            with write_lock:
                stats["fail"] += 1
            return
        rec = {
            "id": rec_id,
            "source_id": row["source_id"],
            "text": cleaned,
            "label": 1,
            "generator": mkey,
            "generator_family": MODEL_CONFIGS[mkey]["family"],
            "generator_model_id": MODEL_CONFIGS[mkey]["model"],
            "gen_type": gtype,
            "lang": row["lang"],
            "format_style": row["format_style"],
            "length": len(cleaned),
            "url": row["url"],
            "domain": row["domain"],
            "source_kind": "openrouter_api",
        }
        with write_lock:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            tot = stats["ok"] + stats["fail"]
            if tot % 50 == 0 or tot == len(tasks):
                print(
                    f"  [OpenRouter synth] {tot}/{len(tasks)} | ok={stats['ok']} fail={stats['fail']} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(worker, tasks))
    print(f"Finished OpenRouter synthetic: ok={stats['ok']} fail={stats['fail']} in {time.time()-t0:.1f}s", flush=True)


def run_robustness_generation(args) -> None:
    """Generate paraphrased LLM texts, lightly LLM-edited human texts, and non-web LLM pairs."""
    keys = load_openrouter_keys()
    pool = KeyPool(keys)
    pub = pd.read_parquet(ROOT / "starter/public.parquet")
    nonweb_h = pd.read_parquet(DATA / "nonweb_human.parquet")
    out_jsonl = DATA / "robustness_generated.jsonl"

    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    tasks = []
    # 1. Paraphrasing attack: 180 LLM docs from public.parquet (stratified across generators & EN/RU)
    pub_llm = pub[(pub["label"] == 1) & (pub["lang"].isin(["en", "ru"])) & (pub["length"] <= 5000)].sample(
        n=min(180, len(pub[pub["label"] == 1])), random_state=42
    )
    for idx, (_, r) in enumerate(pub_llm.iterrows()):
        rid = f"rob_para_{r['id']}"
        if rid in done_ids:
            continue
        mkey = "nemotron-3.5-lightning" if idx % 2 == 0 else "liquid-lfm-3-1.7b"
        if r["lang"] == "ru":
            prompt = (
                "Перефразируй приведённый ниже текст на русском языке так, чтобы он звучал максимально естественно и живо, как написанный человеком. "
                "Измени структуру предложений и синонимы, сохрани смысл и примерный объём. Выведи только перефразированный текст без комментариев.\n\n"
                f"{r['text'][:4000]}"
            )
        else:
            prompt = (
                "Paraphrase the following text in English so that it reads naturally and conversationally, as if written by a human. "
                "Vary sentence structure and wording while keeping the meaning and approximate length. Output only the paraphrased text.\n\n"
                f"{r['text'][:4000]}"
            )
        tasks.append((rid, "paraphrased_llm", r["id"], 1, r["generator"], mkey, r["lang"], "web", prompt))

    # 2. Borderline case: 180 Human docs from public.parquet lightly copy-edited by LLM
    pub_hum = pub[(pub["label"] == 0) & (pub["lang"].isin(["en", "ru"])) & (pub["length"] >= 500) & (pub["length"] <= 4500)].sample(
        n=180, random_state=42
    )
    for idx, (_, r) in enumerate(pub_hum.iterrows()):
        rid = f"rob_edit_{r['id']}"
        if rid in done_ids:
            continue
        mkey = "nemotron-3.5-lightning" if idx % 2 == 0 else "nemotron-3-ultra-550b"
        if r["lang"] == "ru":
            prompt = (
                "Выполни лёгкую корректорскую правку текста ниже: исправь только опечатки, пунктуацию и явные грамматические ошибки. "
                "НЕ переписывай абзацы и НЕ меняй стиль автора. Выведи только отредактированный текст.\n\n"
                f"{r['text'][:4000]}"
            )
        else:
            prompt = (
                "Perform light copy-editing on the text below: fix only typos, punctuation, and clear grammar errors. "
                "Do NOT rewrite sentences or alter the author's original voice and structure. Output only the edited text.\n\n"
                f"{r['text'][:4000]}"
            )
        tasks.append((rid, "human_light_edited", r["id"], 0, "human+light_edit", mkey, r["lang"], "web", prompt))

    # 3. Non-web LLM counterparts (forum_qa, scientific, code_in_text)
    for idx, (_, r) in enumerate(nonweb_h.iterrows()):
        rid = f"rob_nonweb_{r['content_domain']}_{r['source_id']}"
        if rid in done_ids:
            continue
        mkey = ["nemotron-3.5-lightning", "nemotron-3-ultra-550b", "liquid-lfm-3-1.7b"][idx % 3]
        tw = max(80, min(500, len(r["text"].split())))
        dom = r["content_domain"]
        if r["lang"] == "ru":
            dom_hint = {"forum_qa": "сообщение/ответ на форуме", "scientific": "фрагмент научной статьи", "code_in_text": "технический пост с примером кода"}[dom]
            prompt = (
                f"Напиши {dom_hint} на русском языке на ту же тему, что и текст ниже (примерно {tw} слов). "
                f"Выведи только сам текст без пояснений.\n\nИсходный текст:\n{r['text'][:3500]}"
            )
        else:
            dom_hint = {"forum_qa": "a forum/Q&A post", "scientific": "a scientific paper excerpt/abstract", "code_in_text": "a technical post with code"}[dom]
            prompt = (
                f"Write {dom_hint} in English on the same topic as the text below (about {tw} words). "
                f"Output only the text without commentary.\n\nSource text:\n{r['text'][:3500]}"
            )
        tasks.append((rid, f"nonweb_{dom}", r["source_id"], 1, mkey, mkey, r["lang"], dom, prompt))

    print(f"Robustness generation tasks: {len(tasks)} (already done: {len(done_ids)})", flush=True)
    write_lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}
    t0 = time.time()

    def worker(item):
        rid, kind, orig_id, label, orig_gen, mkey, lang, dom, prompt = item
        raw = call_openrouter(pool, mkey, prompt, temperature=0.7)
        if not raw:
            with write_lock:
                stats["fail"] += 1
            return
        cleaned = clean_generation(raw, "markdown")
        if len(cleaned) < 150:
            with write_lock:
                stats["fail"] += 1
            return
        rec = {
            "id": rid,
            "kind": kind,
            "orig_id": orig_id,
            "text": cleaned,
            "label": label,
            "orig_generator": orig_gen,
            "editor_model": mkey,
            "lang": lang,
            "content_domain": dom,
            "length": len(cleaned),
        }
        with write_lock:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            tot = stats["ok"] + stats["fail"]
            if tot % 40 == 0 or tot == len(tasks):
                print(f"  [Robustness gen] {tot}/{len(tasks)} | ok={stats['ok']} fail={stats['fail']} | {time.time()-t0:.1f}s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(worker, tasks))
    print(f"Finished Robustness gen: ok={stats['ok']} fail={stats['fail']} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "robustness", "both"], default="both")
    ap.add_argument("--limit", type=int, default=1400)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.mode in ("synthetic", "both"):
        run_synthetic_generation(args)
    if args.mode in ("robustness", "both"):
        run_robustness_generation(args)


if __name__ == "__main__":
    main()
