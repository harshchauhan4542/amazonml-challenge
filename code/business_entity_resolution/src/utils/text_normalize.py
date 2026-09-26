"""Text normalization shared by blocking-key generation and feature engineering.

Single source of truth: both the blocker and the feature extractor import these
functions so that a "normalized exact match" feature and a "normalized exact match"
blocking key can never silently drift apart.
"""

from __future__ import annotations

import re
import unicodedata

# Ranked longest-first so "private limited" matches before "limited" inside it.
_LEGAL_SUFFIXES = sorted(
    [
        "private limited", "pvt ltd", "pvt. ltd.", "pvt.ltd", "pvt ltd.",
        "private ltd", "public limited", "limited liability company",
        "limited", "ltd", "llp", "llc", "inc", "incorporated", "corporation",
        "corp", "company", "co", "sarl", "s.a.s", "sas", "plc", "gmbh",
        "enterprises", "enterprise", "pvt", "private",
    ],
    key=len,
    reverse=True,
)
_SUFFIX_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _LEGAL_SUFFIXES) + r")\b\.?",
    re.IGNORECASE,
)
_PUNCT_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)
_WS_PATTERN = re.compile(r"\s+")
_DIGIT_PATTERN = re.compile(r"\d+")

_ADDR_ABBREV = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "dr": "drive", "ln": "lane", "ct": "court", "apt": "apartment",
    "bldg": "building", "hwy": "highway", "pkwy": "parkway", "sq": "square",
}


def normalize_name(s: str, strip_suffix: bool = True) -> str:
    """Lowercase, Unicode-normalize, optionally strip legal suffixes, strip punctuation."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("&", " and ")
    if strip_suffix:
        s = _SUFFIX_PATTERN.sub(" ", s)
    s = _PUNCT_PATTERN.sub(" ", s)
    s = _WS_PATTERN.sub(" ", s).strip()
    return s


def normalize_address(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).lower()
    s = _PUNCT_PATTERN.sub(" ", s)
    s = _WS_PATTERN.sub(" ", s).strip()
    tokens = [_ADDR_ABBREV.get(tok, tok) for tok in s.split()]
    return " ".join(tokens)


def digit_tokens(s: str) -> set[str]:
    """Numeric tokens in a normalized address — street numbers, PIN/ZIP codes, unit numbers.

    Filters length-1 digits (floor numbers, unit letters-as-digits) which are too common
    to be a useful blocking/matching signal on their own.
    """
    return {t for t in _DIGIT_PATTERN.findall(s) if len(t) >= 2}


def char_ngrams(s: str, n_min: int = 2, n_max: int = 4) -> set[str]:
    s = s.replace(" ", "")
    grams: set[str] = set()
    for n in range(n_min, n_max + 1):
        if len(s) < n:
            if s:
                grams.add(s)
            continue
        grams.update(s[i : i + n] for i in range(len(s) - n + 1))
    return grams


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0
