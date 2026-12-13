"""
Length-invariant stylometric, lexical, burstiness, compression, and typography feature extractor
for multilingual (EN/RU/other) web documents.

Shared between research experiments (Sections 4.1, 4.2, 4.4) and final `predict.py`.
Fast (~2s for 4,000 docs), deterministic, no NaN/inf, safe up to 650k+ char inputs.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

MAX_CHARS = 12000

RE_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
RE_SENT = re.compile(r"[.!?…]+(?:\s+|$)")
RE_MD_HEADER = re.compile(r"(?m)^#{1,6}\s")
RE_MD_BOLD = re.compile(r"\*\*[^*\n]{2,80}\*\*")
RE_MD_BULLET = re.compile(r"(?m)^\s*[-*•]\s")
RE_MD_NUM = re.compile(r"(?m)^\s*\d+\.\s")
RE_URL = re.compile(r"https?://\S+")
RE_CODE = re.compile(r"```")
RE_DBLSPACE_NL = re.compile(r"  \n")
RE_TABLE_PIPE = re.compile(r"(?m)^\|.+\|")

EN_FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours"}
RU_FIRST_PERSON = {"я", "мне", "меня", "мой", "моя", "моё", "мои", "мы", "нам", "нас", "наш", "наша", "наши"}

EN_DISCOURSE = re.compile(
    r"\b(furthermore|moreover|additionally|however|nevertheless|consequently|therefore|"
    r"in conclusion|to summarize|in summary|overall|notably|importantly|"
    r"it is worth noting|it is important to|plays a crucial role|delve into|comprehensive|"
    r"landscape|tapestry|foster|leverage|facilitate|enhance|ensure that)\b",
    re.I,
)
RU_DISCOURSE = re.compile(
    r"\b(кроме того|более того|таким образом|в заключение|подводя итог|в целом|"
    r"важно отметить|стоит отметить|следует отметить|необходимо отметить|"
    r"тем не менее|вместе с тем|безусловно|несомненно|ключевую роль|значительно|"
    r"эффективно|комплексный|оптимальный|разнообразный|существенно)\b",
    re.I,
)


def _shannon_entropy(items) -> float:
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def _mattr(words: List[str], window: int = 100) -> float:
    n = len(words)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(words)) / n
    # Sliding window TTR (O(N))
    counts = Counter(words[:window])
    uniq = len(counts)
    total = uniq / window
    steps = 1
    for i in range(window, n):
        w_out = words[i - window]
        w_in = words[i]
        counts[w_out] -= 1
        if counts[w_out] == 0:
            del counts[w_out]
            uniq -= 1
        if counts[w_in] == 0:
            uniq += 1
        counts[w_in] += 1
        total += uniq / window
        steps += 1
    return total / steps


def extract_one(raw_text: str) -> Dict[str, float]:
    s_full = raw_text if isinstance(raw_text, str) else ""
    raw_len = len(s_full)
    s = s_full[:MAX_CHARS]
    n_chars = len(s)
    if n_chars == 0:
        return _zero_row()

    scale_1k = 1000.0 / max(n_chars, 1)

    # Compression ratio (full capped & fixed 2000-char prefix for length-invariance)
    b_full = s.encode("utf-8", errors="ignore")
    z_full = len(zlib.compress(b_full, level=6)) / max(len(b_full), 1)
    b_pre = s[:2000].encode("utf-8", errors="ignore")
    z_pre = len(zlib.compress(b_pre, level=6)) / max(len(b_pre), 1)

    # Script / character classes
    n_lat = 0
    n_cyr = 0
    n_dig = 0
    n_ws = 0
    n_upper = 0
    n_alpha = 0
    n_non_ascii = 0
    for ch in s:
        o = ord(ch)
        if o > 127:
            n_non_ascii += 1
        if ch.isspace():
            n_ws += 1
        elif ch.isdigit():
            n_dig += 1
        elif ch.isalpha():
            n_alpha += 1
            if ch.isupper():
                n_upper += 1
            if (65 <= o <= 90) or (97 <= o <= 122):
                n_lat += 1
            elif 0x0400 <= o <= 0x04FF:
                n_cyr += 1

    # Words
    words_raw = RE_WORD.findall(s)
    words = [w.lower() for w in words_raw]
    n_words = len(words)
    if n_words > 0:
        wlens = np.array([len(w) for w in words], dtype=np.float32)
        w_mean = float(wlens.mean())
        w_std = float(wlens.std())
        w_long = float((wlens > 8).mean())
        w_short = float((wlens <= 3).mean())
        w_allcap = float(sum(1 for w in words_raw if len(w) >= 2 and w.isupper()) / n_words)

        w200 = words[:200]
        c200 = Counter(w200)
        hapax_200 = sum(1 for c in c200.values() if c == 1) / len(w200)
        mattr_100 = _mattr(words[:1000], 100)
        word_ent = _shannon_entropy(w200)

        w250 = words[:250]
        bi = list(zip(w250, w250[1:]))
        tri = list(zip(w250, w250[1:], w250[2:]))
        bi_uniq = len(set(bi)) / max(len(bi), 1)
        tri_uniq = len(set(tri)) / max(len(tri), 1)

        fp_ratio = sum(1 for w in words if w in EN_FIRST_PERSON or w in RU_FIRST_PERSON) / n_words
    else:
        w_mean = w_std = w_long = w_short = w_allcap = 0.0
        hapax_200 = mattr_100 = word_ent = bi_uniq = tri_uniq = fp_ratio = 0.0

    # Sentences & burstiness
    sents = [x.strip() for x in RE_SENT.split(s) if len(x.strip()) >= 5]
    if len(sents) >= 2:
        slens = np.array([len(RE_WORD.findall(x)) for x in sents], dtype=np.float32)
        slens = slens[slens > 0]
        if len(slens) >= 2:
            s_mean = float(slens.mean())
            s_std = float(slens.std())
            s_cv = s_std / (s_mean + 1e-6)
            q25, q75 = np.percentile(slens, [25, 75])
            s_iqr_ratio = float((q75 - q25) / (s_mean + 1e-6))
            starters = [RE_WORD.findall(x.lower())[0] for x in sents if RE_WORD.findall(x)]
            s_start_uniq = len(set(starters[:50])) / max(len(starters[:50]), 1)
        else:
            s_mean = float(slens.mean()) if len(slens) else 0.0
            s_std = s_cv = s_iqr_ratio = 0.0
            s_start_uniq = 1.0
    else:
        s_mean = float(n_words)
        s_std = s_cv = s_iqr_ratio = 0.0
        s_start_uniq = 1.0

    # Paragraphs
    paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
    if len(paras) >= 2:
        plens = np.array([len(p) for p in paras], dtype=np.float32)
        p_mean = float(plens.mean())
        p_std = float(plens.std())
        p_cv = p_std / (p_mean + 1e-6)
    else:
        p_mean = float(n_chars)
        p_std = p_cv = 0.0

    # Discourse markers
    disc_en = len(EN_DISCOURSE.findall(s)) * scale_1k
    disc_ru = len(RU_DISCOURSE.findall(s)) * scale_1k

    row = {
        # Length-invariant compression & entropy
        "zlib_ratio_full": float(z_full),
        "zlib_ratio_2k": float(z_pre),
        "char_entropy": float(_shannon_entropy(s[:3000])),
        "word_entropy_200": float(word_ent),
        # Lexical diversity & word shape
        "mattr_100": float(mattr_100),
        "hapax_200": float(hapax_200),
        "word_len_mean": float(w_mean),
        "word_len_std": float(w_std),
        "long_word_ratio": float(w_long),
        "short_word_ratio": float(w_short),
        "allcap_word_ratio": float(w_allcap),
        "bigram_uniq": float(bi_uniq),
        "trigram_uniq": float(tri_uniq),
        "first_person_ratio": float(fp_ratio),
        "discourse_en_1k": float(disc_en),
        "discourse_ru_1k": float(disc_ru),
        "discourse_any_1k": float(disc_en + disc_ru),
        # Sentence & paragraph burstiness
        "sent_len_mean": float(s_mean),
        "sent_len_std": float(s_std),
        "sent_len_cv": float(s_cv),
        "sent_iqr_ratio": float(s_iqr_ratio),
        "sent_start_uniq": float(s_start_uniq),
        "para_len_mean": float(p_mean),
        "para_len_std": float(p_std),
        "para_len_cv": float(p_cv),
        "paras_per_1k": float(len(paras) * scale_1k),
        # Script & char profile
        "latin_ratio": float(n_lat / max(n_alpha, 1)),
        "cyrillic_ratio": float(n_cyr / max(n_alpha, 1)),
        "upper_ratio": float(n_upper / max(n_alpha, 1)),
        "digit_ratio": float(n_dig / max(n_chars, 1)),
        "ws_ratio": float(n_ws / max(n_chars, 1)),
        "non_ascii_ratio": float(n_non_ascii / max(n_chars, 1)),
        # Punctuation per 1k chars
        "comma_1k": float(s.count(",") * scale_1k),
        "period_1k": float(s.count(".") * scale_1k),
        "exclam_1k": float(s.count("!") * scale_1k),
        "quest_1k": float(s.count("?") * scale_1k),
        "colon_1k": float(s.count(":") * scale_1k),
        "semicolon_1k": float(s.count(";") * scale_1k),
        "emdash_1k": float(s.count("—") * scale_1k),
        "endash_1k": float(s.count("–") * scale_1k),
        "hyphen_1k": float(s.count("-") * scale_1k),
        "quote_1k": float((s.count('"') + s.count("«") + s.count("»") + s.count("“") + s.count("”")) * scale_1k),
        "paren_1k": float((s.count("(") + s.count(")")) * scale_1k),
        "ellipsis_1k": float((s.count("...") + s.count("…")) * scale_1k),
        "newline_1k": float(s.count("\n") * scale_1k),
        # Markdown / web structure indicators (per 1k)
        "md_header_1k": float(len(RE_MD_HEADER.findall(s)) * scale_1k),
        "md_bold_1k": float(len(RE_MD_BOLD.findall(s)) * scale_1k),
        "md_bullet_1k": float(len(RE_MD_BULLET.findall(s)) * scale_1k),
        "md_numlist_1k": float(len(RE_MD_NUM.findall(s)) * scale_1k),
        "dblspace_nl_1k": float(len(RE_DBLSPACE_NL.findall(s)) * scale_1k),
        "table_pipe_1k": float(len(RE_TABLE_PIPE.findall(s)) * scale_1k),
        "url_1k": float(len(RE_URL.findall(s)) * scale_1k),
        "codeblock_1k": float(len(RE_CODE.findall(s)) * scale_1k),
        # Explicit length features (kept separate so confounder-free ablation can exclude them)
        "log_chars": float(math.log1p(raw_len)),
        "log_words": float(math.log1p(n_words)),
    }
    return row


def _zero_row() -> Dict[str, float]:
    return {k: 0.0 for k in extract_one("hello world. second sentence.")}


STYLOMETRIC_ONLY_COLS = [
    "zlib_ratio_full", "zlib_ratio_2k", "char_entropy", "word_entropy_200",
    "mattr_100", "hapax_200", "word_len_mean", "word_len_std", "long_word_ratio",
    "short_word_ratio", "allcap_word_ratio", "bigram_uniq", "trigram_uniq",
    "first_person_ratio", "discourse_en_1k", "discourse_ru_1k", "discourse_any_1k",
    "sent_len_mean", "sent_len_std", "sent_len_cv", "sent_iqr_ratio", "sent_start_uniq",
    "para_len_mean", "para_len_std", "para_len_cv", "paras_per_1k",
    "latin_ratio", "cyrillic_ratio", "upper_ratio", "digit_ratio", "ws_ratio", "non_ascii_ratio",
    "comma_1k", "period_1k", "exclam_1k", "quest_1k", "colon_1k", "semicolon_1k",
    "emdash_1k", "endash_1k", "hyphen_1k", "quote_1k", "paren_1k", "ellipsis_1k", "newline_1k",
]

STRUCTURE_AND_LENGTH_COLS = [
    "md_header_1k", "md_bold_1k", "md_bullet_1k", "md_numlist_1k",
    "dblspace_nl_1k", "table_pipe_1k", "url_1k", "codeblock_1k",
    "log_chars", "log_words",
]


def extract_features_df(texts: Sequence[str]) -> pd.DataFrame:
    rows = [extract_one(t) for t in texts]
    return pd.DataFrame(rows)
