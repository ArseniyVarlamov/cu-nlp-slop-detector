"""
Family 3: Zero-shot LLM-Judge detector via OpenRouter API (for Sections 4.2 & 4.4).

Evaluates documents with a calibrated 0-100 probability rubric (strict JSON output),
resume-safe append-JSONL, multi-key rotation, deterministic temperature=0.0.
NOTE: Used ONLY in the research evaluation (explicitly permitted by rules);
NEVER called inside final `predict.py`.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def load_keys() -> List[str]:
    env_path = Path(os.path.expanduser("~/.config/openrouter/env"))
    keys = []
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEYS="):
            keys.extend([k.strip() for k in line.split("=", 1)[1].split(",") if k.strip()])
        elif line.startswith("OPENROUTER_API_KEY="):
            k = line.split("=", 1)[1].strip()
            if k:
                keys.append(k)
    seen, uniq = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            uniq.append(k)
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


SYSTEM_PROMPT = (
    "You are a forensic linguistics and NLP specialist auditing web pages for LLM-generated text. "
    "Note that BOTH human and LLM web pages often contain Markdown headings (#, ##), bold text, or bullet lists "
    "because HTML pages were converted to Markdown—do NOT judge by Markdown presence alone. "
    "Focus on prose predictability, stylistic uniformity, generic hedging/transitions, lack of quirky human voice, "
    "and LLM rewrite patterns in any language (English, Russian, or other). "
    "Return ONLY valid JSON: {\"prob_llm\": <integer 0..100>, \"pred\": <0 or 1>, \"reason\": \"<brief <=12 words>\"}."
)

JSON_RE = re.compile(r"\{[^{}]*\}")
NUM_RE = re.compile(r"prob_llm[\"'\s:]+(\d+(?:\.\d+)?)")


def judge_one(pool: KeyPool, text: str, model: str, extra: Dict, retries: int = 6) -> Optional[Dict]:
    # Head + tail snippet for long docs (keeps judge fast and informative)
    s = text if isinstance(text, str) else ""
    if len(s) > 3600:
        snippet = s[:2200] + "\n\n[...]\n\n" + s[-1200:]
    else:
        snippet = s
    user_msg = (
        "Classify whether the following web document was written by a human (0) or generated/rewritten by an LLM (1). "
        "Output ONLY the JSON object.\n\n"
        f"DOCUMENT:\n{snippet}"
    )

    for att in range(retries):
        key = pool.next_key()
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 160,
            "temperature": 0.0,
            **extra,
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://cu.ru/nlp-research",
                "X-Title": "CU NLP Zero-Shot Judge",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                d = json.loads(r.read())
                raw = (d["choices"][0]["message"].get("content") or "").strip()
                if not raw:
                    time.sleep(1.0)
                    continue
                m = JSON_RE.search(raw)
                if m:
                    try:
                        obj = json.loads(m.group(0))
                        p = float(obj.get("prob_llm", 50))
                        p = max(0.0, min(100.0, p)) / 100.0
                        pred = int(obj.get("pred", 1 if p >= 0.5 else 0))
                        return {"score": p, "pred": pred, "reason": str(obj.get("reason", ""))[:120]}
                    except Exception:
                        pass
                m2 = NUM_RE.search(raw)
                if m2:
                    p = max(0.0, min(100.0, float(m2.group(1)))) / 100.0
                    return {"score": p, "pred": 1 if p >= 0.5 else 0, "reason": raw[:80]}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(18.0, 2.0 * (att + 1)) + random.random() * 1.5)
            else:
                return None
        except Exception:
            time.sleep(2.0 * (att + 1))
    return None


def run_judge(input_path: Path, out_jsonl: Path, model: str, effort: str, workers: int, limit: int = 0) -> None:
    keys = load_keys()
    pool = KeyPool(keys)
    df = pd.read_parquet(input_path) if str(input_path).endswith(".parquet") else pd.read_json(input_path, lines=True, dtype={"id": str})
    df["id"] = df["id"].astype(str)
    if limit > 0 and limit < len(df):
        df = df.head(limit)

    done = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                try:
                    done.add(str(json.loads(line)["id"]))
                except Exception:
                    pass

    todo = [r for _, r in df.iterrows() if str(r["id"]) not in done]
    print(f"[LLM-Judge {model}] Input={input_path.name} total={len(df)} todo={len(todo)} (done={len(done)})", flush=True)

    extra = {"reasoning": {"effort": effort}} if effort else {}
    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}
    t0 = time.time()

    def work(row):
        res = judge_one(pool, row["text"], model, extra)
        if res is None:
            # Safe fallback neutral score so zero ids are ever missing
            res = {"score": 0.5, "pred": 0, "reason": "api_error", "failed": True}
            ok = False
        else:
            res["failed"] = False
            ok = True
        rec = {"id": str(row["id"]), **res}
        with lock:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if ok:
                stats["ok"] += 1
            else:
                stats["fail"] += 1
            tot = stats["ok"] + stats["fail"]
            if tot % 100 == 0 or tot == len(todo):
                print(
                    f"  [Judge] {tot}/{len(todo)} | ok={stats['ok']} fail={stats['fail']} | {tot/max(time.time()-t0,1):.1f} doc/s | {time.time()-t0:.1f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))

    # Write clean deduplicated CSV alongside JSONL
    rows = []
    for line in out_jsonl.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    out_df = pd.DataFrame(rows).drop_duplicates(subset=["id"], keep="last")
    csv_path = out_jsonl.with_suffix(".csv")
    out_df[["id", "score", "pred"]].to_csv(csv_path, index=False)
    print(f"Saved {csv_path}: {len(out_df)} rows (failed={out_df['failed'].sum() if 'failed' in out_df else 0})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="nvidia/nemotron-3.5-lightning:free")
    ap.add_argument("--effort", default="none")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run_judge(Path(args.input), Path(args.out), args.model, args.effort, args.workers, args.limit)


if __name__ == "__main__":
    main()
