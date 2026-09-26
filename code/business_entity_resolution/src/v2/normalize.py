"""Normalization for the v2 pipeline, built from the perturbation patterns measured in the
train data (see the v2 notes in Entity_Resolution_Architecture.md):

  * names transliterated into Devanagari / Bengali etc. (~5% of S2/S3 names) — handled
    with `unidecode` plus a consonant "skeleton" that tolerates phonetic spelling
    ("phuds" ~ "foods", "injiniyring" ~ "engineering");
  * legal suffixes in English and transliterated forms ("praivet limitet", "elelpi");
  * appended phone numbers, bracketed prefixes ("[INC]"), accents, case, punctuation;
  * addresses with reordered components, leading zeros ("001928"), abbreviations, full
    state names vs codes, and literal "null".
"""

from __future__ import annotations

import re
import unicodedata

from unidecode import unidecode

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_REPEAT = re.compile(r"(.)\1+")
_LONG_DIGITS = re.compile(r"\d{6,}")

# English + transliterated legal-form tokens (the transliterated ones are the most frequent
# tokens of non-Latin names after unidecode + letter-collapse, measured on train_source3).
_SUFFIX_TOKENS = {
    "private", "pvt", "limited", "ltd", "llp", "llc", "inc", "incorporated", "corporation",
    "corp", "company", "co", "plc", "gmbh", "sarl", "sas", "sa", "lp", "pc", "pllc", "ltda",
    "praivet", "praibhet", "piraivet", "praivr", "praivt", "prayvet", "pra", "li", "limitet",
    "limird", "limted", "limitd", "elelpi", "elpi", "ink", "inkorporeted", "korporeshn",
}

_ADDR_ABBREV = {
    "rd": "road", "st": "street", "str": "street", "ave": "avenue", "av": "avenue", "blvd": "boulevard",
    "dr": "drive", "ln": "lane", "ct": "court", "apt": "apartment", "bldg": "building",
    "hwy": "highway", "pkwy": "parkway", "sq": "square", "pl": "place", "cir": "circle",
    "ter": "terrace", "trl": "trail", "ste": "suite", "fl": "floor", "flr": "floor",
    "n": "north", "s": "south", "e": "east", "w": "west", "ne": "northeast", "nw": "northwest",
    "se": "southeast", "sw": "southwest", "mt": "mount", "ft": "fort", "hts": "heights",
    "ngr": "nagar", "rd.": "road", "mg": "mg", "no": "number", "nr": "near", "opp": "opposite",
    # French street types (test-only country)
    "r": "rue", "bd": "boulevard", "bld": "boulevard", "imp": "impasse", "q": "quai", "chem": "chemin",
    "rte": "route", "fbg": "faubourg", "allee": "allee", "pass": "passage", "ndeg": "number",
}

_US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt",
    "virginia": "va", "washington": "wa", "wisconsin": "wi", "wyoming": "wy",
}
_US_STATES_2W = {
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "west virginia": "wv", "district of columbia": "dc",
}
_STATE_2W_RE = re.compile(r"\b(" + "|".join(_US_STATES_2W) + r")\b")
_ADDR_DROP = {"null", "none", "nan", "na"}


# Legal-form tokens learned from an unseen country's own S1 names (empty for training
# countries, whose vocabulary above was learned with labels). Set per process by
# `set_country_profile`, which `CountryIndex` calls when it opens a country.
_LEARNED_SUFFIX: set[str] = set()


def set_country_profile(profile: dict | None) -> None:
    from src.v2.diff_features import set_learned_legal

    tokens = (profile or {}).get("legal_tokens", [])
    _LEARNED_SUFFIX.clear()
    _LEARNED_SUFFIX.update(tokens)
    set_learned_legal(tokens)


def learn_country_profile(s1_names, min_share: float = 0.015, max_len: int = 5, top: int = 12) -> dict:
    """Label-free legal-form vocabulary for a country: in the clean, deduplicated S1
    reference, legal forms dominate the last token of names (US: llc/inc/corp/pc/pllc,
    India: ltd/llp/co, France: sarl/sas/eurl/sa/sasu/sci/ei)."""
    from collections import Counter

    last, n = Counter(), 0
    for s in s1_names:
        t = _base(s).split()
        if len(t) >= 2:
            n += 1
            last[t[-1]] += 1
    toks = [w for w, c in last.most_common(40) if n and c / n >= min_share and len(w) <= max_len and not w.isdigit()]
    return {"legal_tokens": toks[:top]}


def _base(s: str) -> str:
    if not s:
        return ""
    s = unidecode(unicodedata.normalize("NFKC", s)).lower().replace("&", " and ")
    return _NON_ALNUM.sub(" ", s).strip()


def name_key(s: str) -> str:
    """Latin-script, suffix-free, phone-free name with repeated letters collapsed."""
    s = _LONG_DIGITS.sub(" ", _base(s))
    toks = [_REPEAT.sub(r"\1", t) for t in s.split()]
    toks = [t for t in toks if t not in _SUFFIX_TOKENS and t not in _LEARNED_SUFFIX]
    return " ".join(toks)


_SKEL_SUBS = (("ph", "f"), ("ck", "k"), ("q", "k"), ("c", "k"), ("x", "ks"), ("j", "g"), ("z", "s"), ("w", "v"))
_VOWELS = re.compile(r"[aeiouyh]")


def _skel_tok(t: str) -> str:
    if t.isdigit():
        return t
    for a, b in _SKEL_SUBS:
        t = t.replace(a, b)
    k = _REPEAT.sub(r"\1", t[:1] + _VOWELS.sub("", t[1:]))
    return k


def name_skel(key: str) -> str:
    """Consonant skeleton of a `name_key` (first letter kept; vowels/h dropped)."""
    return " ".join(_skel_tok(t) for t in key.split())


def addr_key(s: str) -> str:
    s = _base(s)
    if not s:
        return ""
    s = _STATE_2W_RE.sub(lambda m: _US_STATES_2W[m.group(1)], s)
    out = []
    for t in s.split():
        if t in _ADDR_DROP:
            continue
        if t.isdigit():
            t = t.lstrip("0") or "0"
        else:
            t = _US_STATES.get(t, _ADDR_ABBREV.get(t, t))
        out.append(t)
    return " ".join(out)


def addr_digits(key: str) -> set[str]:
    return {t for t in key.split() if t.isdigit() and len(t) >= 2}
