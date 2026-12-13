"""
Fast, zero-rate-limit collector of guaranteed pre-2022 human web documents:
  - EN & RU from Common Crawl WET dumps (CC-MAIN-2019-51, CC-MAIN-2020-50, CC-MAIN-2021-49)
  - Supplemented for EN clean web prose from HuggingFaceFW/fineweb (CC-MAIN-2020-50, CC-MAIN-2021-49) via HTTP-range parquet.

Produces:
  - data/human_pre2022.parquet  (1,400 deduplicated web articles: 700 EN + 700 RU, 50% Markdown / 50% plain)
  - data/nonweb_human.parquet   (300+ out-of-domain pre-2022 docs: forum_qa, scientific, code_in_text)
"""
from __future__ import annotations

import gzip
import hashlib
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "cu-nlp-slop-research/1.0"}


def clean_domain(u: str) -> str:
    try:
        return urlparse(u or "").netloc.lower().lstrip("www.")
    except Exception:
        return ""


def normalize_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def is_clean_article(txt: str, lang: str) -> bool:
    """Filter out navigation junk, cookie walls, link farms, and low-prose pages."""
    L = len(txt)
    if L < 300 or L > 10000:
        return False
    lines = [ln.strip() for ln in txt.split("\n") if ln.strip()]
    if len(lines) < 3:
        return False
    avg_line = sum(len(ln) for ln in lines) / len(lines)
    if avg_line < 35:  # filters pure nav menus
        return False
    # Check script purity
    alpha = [c for c in txt[:2000] if c.isalpha()]
    if len(alpha) < 120:
        return False
    if lang == "en":
        lat = sum(1 for c in alpha if ("a" <= c.lower() <= "z"))
        if lat / len(alpha) < 0.85:
            return False
    elif lang == "ru":
        cyr = sum(1 for c in alpha if ("\u0400" <= c <= "\u04ff"))
        if cyr / len(alpha) < 0.70:
            return False
    return True


def apply_web_markdown(text: str, rng: random.Random) -> str:
    """Format a plain web article into realistic HTML->Markdown (matching public.parquet human distribution)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return text
    out = []
    first = paras[0]
    first_lines = first.split("\n")
    if len(first_lines) > 1 and 8 <= len(first_lines[0].strip()) <= 110:
        out.append(f"{'#' if rng.random() < 0.65 else '##'} {first_lines[0].strip()}")
        rest = "\n".join(first_lines[1:]).strip()
        if rest:
            out.append(rest)
        start_idx = 1
    elif 10 <= len(first) <= 110 and not first.endswith("."):
        out.append(f"{'#' if rng.random() < 0.65 else '##'} {first}")
        start_idx = 1
    else:
        # Derive heading from opening clause or leave clean
        start_idx = 0

    for p in paras[start_idx:]:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if len(lines) == 1 and 8 <= len(lines[0]) <= 85 and not lines[0].endswith((".", "!", "?", ",")) and rng.random() < 0.75:
            out.append(f"## {lines[0]}")
        elif len(lines) >= 3 and all(len(ln) < 130 for ln in lines) and rng.random() < 0.55:
            out.append("\n".join(f"* {ln.lstrip('-*• ')}" for ln in lines))
        else:
            if rng.random() < 0.30 and ":" in p[:65]:
                head, tail = p.split(":", 1)
                if 3 <= len(head) <= 45 and "\n" not in head:
                    p = f"**{head.strip()}:**{tail}"
            out.append(p)
    return "\n\n".join(out)


def stream_cc_wet(dump: str, target_en: int, target_ru: int, file_indices=(0, 50, 200)) -> List[Dict]:
    """Stream EN and RU records directly from Common Crawl WET with polite backoff."""
    url_list = f"https://data.commoncrawl.org/crawl-data/{dump}/wet.paths.gz"
    paths = None
    for att in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url_list, headers=HEADERS), timeout=20) as r:
                paths = gzip.decompress(r.read()).decode().splitlines()
            break
        except Exception as e:
            print(f"  [{dump}] paths retry {att+1}: {e}", flush=True)
            time.sleep(2.0 * (att + 1))
    if not paths:
        return []

    year = int(dump.split("-")[2])
    collected: List[Dict] = []
    n_en = 0
    n_ru = 0

    for fi in file_indices:
        if n_en >= target_en and n_ru >= target_ru:
            break
        path = paths[fi % len(paths)]
        url = f"https://data.commoncrawl.org/{path}"
        for att in range(4):
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    gz = gzip.GzipFile(fileobj=resp)
                    buf = b""
                    seen_recs = 0
                    while (n_en < target_en or n_ru < target_ru) and seen_recs < 18000:
                        chunk = gz.read(131072)
                        if not chunk:
                            break
                        buf += chunk
                        parts = buf.split(b"WARC/1.0\r\n")
                        buf = parts[-1]
                        for raw_rec in parts[1:-1]:
                            seen_recs += 1
                            sep = raw_rec.find(b"\r\n\r\n")
                            if sep < 0:
                                continue
                            hdr = raw_rec[:sep].decode("latin1", errors="ignore")
                            if "WARC-Type: conversion" not in hdr:
                                continue
                            lang = None
                            if "WARC-Identified-Content-Language: eng" in hdr:
                                lang = "en"
                                if n_en >= target_en:
                                    continue
                            elif "WARC-Identified-Content-Language: rus" in hdr:
                                lang = "ru"
                                if n_ru >= target_ru:
                                    continue
                            else:
                                continue
                            m_uri = re.search(r"WARC-Target-URI:\s*(\S+)", hdr)
                            url_str = m_uri.group(1) if m_uri else ""
                            dom = clean_domain(url_str)
                            if not dom:
                                continue
                            body = raw_rec[sep + 4:].decode("utf-8", errors="ignore")
                            txt = normalize_text(body)
                            if not is_clean_article(txt, lang):
                                continue
                            collected.append({
                                "source_id": hashlib.sha1(f"{url_str}::{txt[:200]}".encode()).hexdigest()[:16],
                                "text_plain": txt,
                                "lang": lang,
                                "url": url_str,
                                "domain": dom,
                                "dump": dump,
                                "year": year,
                                "source_dataset": f"CommonCrawl-WET/{dump}",
                                "length_plain": len(txt),
                            })
                            if lang == "en":
                                n_en += 1
                            else:
                                n_ru += 1
                break
            except Exception as e:
                print(f"  [{dump} fi={fi}] retry {att+1}: {e}", flush=True)
                time.sleep(2.5 * (att + 1))
        print(f"  [{dump} fi={fi}] progress: en={n_en}/{target_en}, ru={n_ru}/{target_ru}", flush=True)
    return collected


def fetch_fineweb_en(dump: str, n_row_groups: int = 3) -> List[Dict]:
    """Read clean EN web pages directly from HuggingFaceFW/fineweb parquet row groups."""
    fs = fsspec.filesystem("https")
    url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/data/{dump}/000_00000.parquet"
    year = int(dump.split("-")[2])
    out: List[Dict] = []
    with fs.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(min(n_row_groups, pf.num_row_groups)):
            df = pf.read_row_group(rg, columns=["text", "url", "dump"]).to_pandas()
            for _, r in df.iterrows():
                txt = normalize_text(r["text"])
                if not is_clean_article(txt, "en"):
                    continue
                u = str(r["url"] or "")
                dom = clean_domain(u)
                if not dom:
                    continue
                out.append({
                    "source_id": hashlib.sha1(f"{u}::{txt[:200]}".encode()).hexdigest()[:16],
                    "text_plain": txt,
                    "lang": "en",
                    "url": u,
                    "domain": dom,
                    "dump": dump,
                    "year": year,
                    "source_dataset": f"FineWeb/{dump}",
                    "length_plain": len(txt),
                })
    print(f"  [FineWeb {dump}] collected {len(out)} clean EN docs", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    rng = random.Random(42)
    rows: List[Dict] = []

    # 1. Clean EN from FineWeb 2020-50 and 2021-49 (super clean prose + forums/sci/code!)
    rows.extend(fetch_fineweb_en("CC-MAIN-2020-50", n_row_groups=3))
    rows.extend(fetch_fineweb_en("CC-MAIN-2021-49", n_row_groups=3))

    # 2. Clean RU (+ extra EN) from Common Crawl WET 2020-50 and 2021-49 (and 2018-51)
    rows.extend(stream_cc_wet("CC-MAIN-2020-50", target_en=300, target_ru=600, file_indices=(10, 110, 310, 510)))
    rows.extend(stream_cc_wet("CC-MAIN-2021-49", target_en=300, target_ru=600, file_indices=(20, 120, 320, 520)))
    rows.extend(stream_cc_wet("CC-MAIN-2018-51", target_en=200, target_ru=400, file_indices=(30, 130, 330)))

    df_raw = pd.DataFrame(rows).drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    df_raw["prefix_hash"] = df_raw["text_plain"].map(
        lambda s: hashlib.md5(re.sub(r"\s+", " ", s[:300].lower()).encode()).hexdigest()
    )
    df_raw = df_raw.drop_duplicates(subset=["prefix_hash"]).drop(columns=["prefix_hash"]).reset_index(drop=True)
    print(f"\nTotal unique pre-2022 candidates ({time.time()-t0:.1f}s):", df_raw["lang"].value_counts().to_dict(), flush=True)

    # Tag non-web domains
    forum_pats = re.compile(r"(forum|reddit\.com|stackoverflow|stackexchange|quora|cyberforum|pikabu|otvet\.|answers\.|talk\.|board|community|discuss|viewtopic|thread)", re.I)
    sci_pats = re.compile(r"(arxiv\.org|ncbi\.nlm\.nih\.gov|pubmed|springer|sciencedirect|cyberleninka|researchgate|academia\.edu|plos\.org|nature\.com|ieee\.org|doi\.org|semanticscholar|biorxiv|jstor|wiley)", re.I)
    code_pats = re.compile(r"(def |class |import |#include|function\s*\(|console\.log|SELECT .+ FROM|public static void|```|std::|return 0;|<\?php)", re.S)

    def tag_domain(row):
        u, t = row["url"], row["text_plain"]
        if sci_pats.search(u):
            return "scientific"
        if code_pats.search(t) and ("github" in u.lower() or "stack" in u.lower() or len(code_pats.findall(t)) >= 2):
            return "code_in_text"
        if forum_pats.search(u):
            return "forum_qa"
        return "web"

    df_raw["content_domain"] = df_raw.apply(tag_domain, axis=1)
    print("Domain tag breakdown:\n", pd.crosstab(df_raw["content_domain"], df_raw["lang"]), flush=True)

    # Reserve non-web samples (disjoint from synthetic train/val/test!)
    nonweb_parts = []
    for dom_tag, target_n in [("forum_qa", 120), ("scientific", 100), ("code_in_text", 100)]:
        sub = df_raw[(df_raw["content_domain"] == dom_tag) & (df_raw["length_plain"] >= 450) & (df_raw["length_plain"] <= 5500)]
        if len(sub):
            nonweb_parts.append(sub.sample(n=min(target_n, len(sub)), random_state=42))
    df_nonweb = pd.concat(nonweb_parts, ignore_index=True) if nonweb_parts else pd.DataFrame()
    used_ids = set(df_nonweb["source_id"]) if len(df_nonweb) else set()

    # Main 1,400 human web docs (700 EN + 700 RU, cap <= 2 per domain, includes 80 short <800 chars each)
    df_web = df_raw[(~df_raw["source_id"].isin(used_ids)) & (df_raw["content_domain"] == "web")].sample(frac=1.0, random_state=42).reset_index(drop=True)
    selected = []
    for lang, n_med, n_short in [("en", 620, 80), ("ru", 620, 80)]:
        sub = df_web[df_web["lang"] == lang]
        dom_counts: Dict[str, int] = {}
        picked_med, picked_short = [], []
        for _, row in sub.iterrows():
            d = row["domain"]
            if dom_counts.get(d, 0) >= 2:
                continue
            L = row["length_plain"]
            if 800 <= L <= 4500 and len(picked_med) < n_med:
                picked_med.append(row)
                dom_counts[d] = dom_counts.get(d, 0) + 1
            elif 350 <= L < 800 and len(picked_short) < n_short:
                picked_short.append(row)
                dom_counts[d] = dom_counts.get(d, 0) + 1
            if len(picked_med) >= n_med and len(picked_short) >= n_short:
                break
        selected.extend(picked_med + picked_short)

    df_human = pd.DataFrame(selected).reset_index(drop=True)
    styles, texts_final = [], []
    for idx, row in df_human.iterrows():
        st = "markdown" if (idx % 2 == 0) else "plain"
        styles.append(st)
        texts_final.append(apply_web_markdown(row["text_plain"], rng) if st == "markdown" else row["text_plain"])
    df_human["format_style"] = styles
    df_human["text"] = texts_final
    df_human["length"] = df_human["text"].str.len()

    out_human = DATA / "human_pre2022.parquet"
    df_human.to_parquet(out_human, index=False)
    print(f"\nSaved {out_human}: {df_human.shape}", flush=True)
    print(pd.crosstab(df_human["lang"], df_human["format_style"]), flush=True)

    out_nonweb = DATA / "nonweb_human.parquet"
    if len(df_nonweb):
        df_nonweb["text"] = df_nonweb["text_plain"]
        df_nonweb["length"] = df_nonweb["text"].str.len()
        df_nonweb.to_parquet(out_nonweb, index=False)
        print(f"Saved {out_nonweb}: {df_nonweb.shape}", flush=True)


if __name__ == "__main__":
    main()
