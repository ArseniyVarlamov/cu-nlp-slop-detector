"""
Collect uniform longitudinal Common Crawl WET slices across ALL 9 years (2018–2026)
for cc_share.csv: years x languages (en, ru) x top domains.

Uses ONE consistent Common Crawl WET extraction pipeline across all 9 years
(eliminating cross-corpus extraction artifacts between 2018–2024 and 2025–2026),
with polite backoff and resume-per-year caching to data/cc_years/<year>.parquet.
"""
from __future__ import annotations

import gzip
import hashlib
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CC_DIR = DATA / "cc_years"
CC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "cu-nlp-slop-longitudinal-study/1.0"}

# One late-year dump per year across 2018-2026 (with backup dump in case of transient 503)
YEAR_DUMPS = {
    2018: ["CC-MAIN-2018-51", "CC-MAIN-2018-47"],
    2019: ["CC-MAIN-2019-51", "CC-MAIN-2019-47", "CC-MAIN-2019-43"],
    2020: ["CC-MAIN-2020-50", "CC-MAIN-2020-45"],
    2021: ["CC-MAIN-2021-49", "CC-MAIN-2021-43"],
    2022: ["CC-MAIN-2022-49", "CC-MAIN-2022-40"],
    2023: ["CC-MAIN-2023-50", "CC-MAIN-2023-40"],
    2024: ["CC-MAIN-2024-51", "CC-MAIN-2024-46"],
    2025: ["CC-MAIN-2025-51", "CC-MAIN-2025-43"],
    2026: ["CC-MAIN-2026-47", "CC-MAIN-2026-43"],
}


def clean_domain(u: str) -> str:
    try:
        dom = urlparse(u or "").netloc.lower().lstrip("www.")
        # Collapse obvious subdomains of major platforms to registrable-like domain for clean grouping
        parts = dom.split(".")
        if len(parts) >= 3 and parts[-2] not in ("co", "com", "org", "net", "gov", "edu", "ac"):
            # Keep e.g. en.wikipedia.org -> wikipedia.org, livejournal.com, blogspot.com, wordpress.com
            if ".".join(parts[-2:]) in (
                "wikipedia.org", "blogspot.com", "wordpress.com", "livejournal.com",
                "medium.com", "reddit.com", "fandom.com", "github.io", "substack.com",
                "yandex.ru", "mail.ru", "rbc.ru", "ria.ru", "dzen.ru", "rambler.ru",
                "ucoz.ru", "narod.ru", "tumblr.com", "wixsite.com", "squarespace.com",
            ):
                return ".".join(parts[-2:])
        return dom
    except Exception:
        return ""


def normalize_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


EN_STOP = {"the", "and", "of", "to", "in", "is", "for", "that", "with", "on", "are", "this", "from", "was"}
RU_STOP = {"и", "в", "на", "не", "что", "с", "по", "для", "как", "из", "от", "это", "к", "но", "или"}
RE_ALPHA_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def detect_lang_fast(txt: str) -> str | None:
    """Fast, uniform EN/RU language detector independent of WARC headers (works identically 2018-2026)."""
    sample = txt[:1500]
    alpha = [c for c in sample if c.isalpha()]
    if len(alpha) < 120:
        return None
    n_a = len(alpha)
    cyr = sum(1 for c in alpha if "\u0400" <= c <= "\u04ff")
    if cyr / n_a >= 0.72:
        words = [w.lower() for w in RE_ALPHA_WORD.findall(sample[:1200])]
        if len(words) >= 20 and sum(1 for w in words if w in RU_STOP) >= 3:
            return "ru"
        return None
    lat = sum(1 for c in alpha if ("a" <= c.lower() <= "z"))
    if lat / n_a >= 0.88:
        words = [w.lower() for w in RE_ALPHA_WORD.findall(sample[:1200])]
        if len(words) >= 20 and sum(1 for w in words if w in EN_STOP) >= 4:
            return "en"
    return None


def is_valid_doc(txt: str, lang: str) -> bool:
    L = len(txt)
    if L < 450 or L > 15000:
        return False
    lines = [ln.strip() for ln in txt.split("\n") if ln.strip()]
    if len(lines) < 3:
        return False
    if sum(len(ln) for ln in lines) / len(lines) < 32:
        return False
    return True


def collect_year(year: int, target_en: int = 1200, target_ru: int = 800) -> pd.DataFrame:
    cache = CC_DIR / f"cc_{year}.parquet"
    if cache.exists():
        df_c = pd.read_parquet(cache)
        print(f"[{year}] loaded cached {cache.name}: {df_c.shape}", flush=True)
        return df_c

    dumps = YEAR_DUMPS[year]
    rows: List[Dict] = []
    seen_ids = set()
    n_en = 0
    n_ru = 0

    for dump in dumps:
        if n_en >= target_en and n_ru >= target_ru:
            break
        paths = None
        url_list = f"https://data.commoncrawl.org/crawl-data/{dump}/wet.paths.gz"
        for att in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url_list, headers=HEADERS), timeout=20) as r:
                    paths = gzip.decompress(r.read()).decode().splitlines()
                break
            except Exception as e:
                print(f"  [{year}/{dump}] paths retry {att+1}: {e}", flush=True)
                time.sleep(3.0 * (att + 1))
        if not paths:
            continue

        # Sample well-spaced WET files (each has ~25-35k pages -> ~10k EN + ~1.2k RU!)
        for fi in [7, 137, 503, 1009, 2017]:
            if n_en >= target_en and n_ru >= target_ru:
                break
            path = paths[fi % len(paths)]
            url = f"https://data.commoncrawl.org/{path}"
            time.sleep(1.5)
            for att in range(4):
                try:
                    req = urllib.request.Request(url, headers=HEADERS)
                    with urllib.request.urlopen(req, timeout=35) as resp:
                        gz = gzip.GzipFile(fileobj=resp)
                        buf = b""
                        scanned = 0
                        while (n_en < target_en or n_ru < target_ru) and scanned < 35000:
                            chunk = gz.read(262144)
                            if not chunk:
                                break
                            buf += chunk
                            parts = buf.split(b"WARC/1.0\r\n")
                            buf = parts[-1]
                            for raw_rec in parts[1:-1]:
                                scanned += 1
                                sep = raw_rec.find(b"\r\n\r\n")
                                if sep < 0:
                                    continue
                                hdr = raw_rec[:sep].decode("latin1", errors="ignore")
                                if "WARC-Type: conversion" not in hdr:
                                    continue
                                m_uri = re.search(r"WARC-Target-URI:\s*(\S+)", hdr)
                                url_str = m_uri.group(1) if m_uri else ""
                                dom = clean_domain(url_str)
                                if not dom:
                                    continue
                                body = raw_rec[sep + 4:].decode("utf-8", errors="ignore")
                                txt = normalize_text(body)
                                if len(txt) < 450 or len(txt) > 15000:
                                    continue
                                lang = detect_lang_fast(txt)
                                if lang == "en":
                                    if n_en >= target_en:
                                        continue
                                elif lang == "ru":
                                    if n_ru >= target_ru:
                                        continue
                                else:
                                    continue
                                if not is_valid_doc(txt, lang):
                                    continue
                                doc_id = hashlib.sha1(f"{year}::{url_str}::{txt[:200]}".encode()).hexdigest()[:16]
                                if doc_id in seen_ids:
                                    continue
                                seen_ids.add(doc_id)
                                rows.append({
                                    "id": f"cc_{year}_{doc_id}",
                                    "year": year,
                                    "dump": dump,
                                    "lang": lang,
                                    "domain": dom,
                                    "url": url_str,
                                    "length": len(txt),
                                    "text": txt,
                                })
                                if lang == "en":
                                    n_en += 1
                                else:
                                    n_ru += 1
                    print(f"  [{year}/{dump} fi={fi}] scanned={scanned} | en={n_en}/{target_en} ru={n_ru}/{target_ru}", flush=True)
                    break
                except Exception as e:
                    print(f"  [{year}/{dump} fi={fi}] retry {att+1}: {e}", flush=True)
                    time.sleep(3.5 * (att + 1))

    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(cache, index=False)
        print(f"[{year}] SAVED {cache.name}: {df.shape} | langs={df['lang'].value_counts().to_dict()}", flush=True)
    return df


def main() -> None:
    t0 = time.time()
    parts = []
    for yr in sorted(YEAR_DUMPS.keys()):
        df_y = collect_year(yr, target_en=1200, target_ru=800)
        if len(df_y):
            parts.append(df_y)
    full = pd.concat(parts, ignore_index=True)
    out = DATA / "cc_2018_2026.parquet"
    full.to_parquet(out, index=False)
    print(f"\n=== SAVED {out}: {full.shape} in {time.time()-t0:.1f}s ===", flush=True)
    print(pd.crosstab(full["year"], full["lang"], margins=True), flush=True)
    print("\nTop 25 domains across 2018-2026:\n", full["domain"].value_counts().head(25), flush=True)


if __name__ == "__main__":
    main()
