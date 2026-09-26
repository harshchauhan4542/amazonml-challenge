""""How do these two records differ?" features — aimed at the data generator's decoys.

Error analysis on the v2 holdout showed the confident false matches are decoy businesses
that copy a real one and change ONE detail, while true copies carry benign perturbations:

  decoy change                              benign copy perturbation
  --------------------------------------    ---------------------------------------------
  legal form (LLP <-> Pvt Ltd, Ltd, Co)     abbreviation / reorder / drop of the same form
  unit/plot number (202 -> 203, 5A -> 10A)   number truncation (4277 -> 427, 196 -> 19)
  added business word (ventures, group,     added filler (services, center, shri, mr, com,
  exports, holdings, public, ...)           partners, dba, formerly, ...)
  one distinctive word substituted          typos, transliteration, junk / URL-style names

Word lists are learned from training pairs (`learn_word_lists`), not hand-written.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from unidecode import unidecode

_NON = re.compile(r"[^a-z0-9]+")
_DIGITS = re.compile(r"\d+")

# Legal-form classes on the raw (transliterated) name. Order matters: first match wins.
_LEGAL = [
    (1, re.compile(r"\b(private|pvt|praivet|praibhet|piraivet|praivr)\b.*\b(limited|ltd|limitet|limird|li)\b|\b(limited|ltd)\b.*\b(private|pvt)\b|\bpvt\b|\bprivate\b|\bpra\b")),
    (2, re.compile(r"\b(llp|elelpi|elpi)\b")),
    (3, re.compile(r"\bllc\b")),
    (4, re.compile(r"\b(inc|incorporated)\b")),
    (5, re.compile(r"\b(corp|corporation)\b")),
    (6, re.compile(r"\b(limited|ltd|limitet|limird)\b")),
    (7, re.compile(r"\b(co|company)\b")),
    (8, re.compile(r"\b(lp|plc|pc|pllc)\b")),
]
# Countries without training labels get their legal forms LEARNED from their own clean S1
# names (see `learn_country_profile`), not from a hand-written list. Each learned form is
# folded into a different existing class (by frequency rank) so the trained "same form" /
# "form conflict" signals transfer. Empty for the training countries.
_LEARNED_LEGAL: dict[str, int] = {}
_RANK_CLASSES = [3, 5, 2, 8, 4, 7, 6, 1]


def set_learned_legal(tokens) -> None:
    _LEARNED_LEGAL.clear()
    for i, t in enumerate(tokens):
        _LEARNED_LEGAL[t] = _RANK_CLASSES[i % len(_RANK_CLASSES)]


def _flat(s: str) -> str:
    return _NON.sub(" ", unidecode(s).lower()).strip()


def legal_form(raw_name: str) -> int:
    s = _flat(raw_name)
    if _LEARNED_LEGAL:
        for t in s.split():
            c = _LEARNED_LEGAL.get(t)
            if c:
                return c
    for code, rx in _LEGAL:
        if rx.search(s):
            return code
    return 0


def numbers(raw_addr: str) -> list[str]:
    return [t.lstrip("0") or "0" for t in _DIGITS.findall(unidecode(raw_addr))]


def _related(a: str, b: str) -> bool:
    """Truncation-type relation between two digit strings (benign copy perturbation)."""
    return len(a) != len(b) and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a))


def _near(t: str, pool: set[str]) -> bool:
    """Typo-tolerant membership: exact, or same first letter and length within 1 and
    >= 70% of characters shared."""
    if t in pool:
        return True
    for u in pool:
        if u[:1] == t[:1] and abs(len(u) - len(t)) <= 1 and len(t) >= 4:
            common = sum((Counter(t) & Counter(u)).values())
            if common >= 0.7 * max(len(t), len(u)):
                return True
    return False


DIFF_FEATURES = [
    "legal_q", "legal_c", "legal_same", "legal_conflict", "legal_one_missing",
    "num_shared", "num_only_q", "num_only_c", "num_unrel_q", "num_unrel_c", "num_trunc_pairs",
    "house_equal", "house_related", "house_differs",
    "tok_only_q", "tok_only_c", "decoy_only_q", "decoy_only_c", "filler_only_c", "other_only_q", "other_only_c",
    "substitution", "concat_contains", "cand_single_token", "cand_url_like",
]


def diff_row(q_raw_name, q_raw_addr, q_nk, c_raw_name, c_raw_addr, c_nk, decoy: set, filler: set) -> list:
    lq, lc = legal_form(q_raw_name), legal_form(c_raw_name)
    nq, nc = numbers(q_raw_addr), numbers(c_raw_addr)
    sq, sc = set(nq), set(nc)
    oq, oc = sq - sc, sc - sq
    trunc = sum(1 for a in oq for b in oc if _related(a, b))
    unrel_q = sum(1 for a in oq if not any(_related(a, b) for b in oc))
    unrel_c = sum(1 for b in oc if not any(_related(a, b) for a in oq))
    hq, hc = (nq[0] if nq else ""), (nc[0] if nc else "")
    tq, tc = set(q_nk.split()), set(c_nk.split())
    only_q = [t for t in tq if not _near(t, tc)]
    only_c = [t for t in tc if not _near(t, tq)]
    dq = sum(t in decoy for t in only_q)
    dc = sum(t in decoy for t in only_c)
    fc = sum(t in filler for t in only_c)
    other_q = len(only_q) - dq - sum(t in filler for t in only_q)
    other_c = len(only_c) - dc - fc
    cq, cc = q_nk.replace(" ", ""), c_nk.replace(" ", "")
    low = c_raw_name.lower()
    return [
        lq, lc, int(lq == lc and lq > 0), int(lq > 0 and lc > 0 and lq != lc), int((lq == 0) != (lc == 0)),
        len(sq & sc), len(oq), len(oc), unrel_q, unrel_c, trunc,
        int(bool(hq) and hq == hc), int(bool(hq) and bool(hc) and _related(hq, hc)), int(bool(hq) and bool(hc) and hq != hc and not _related(hq, hc)),
        len(only_q), len(only_c), dq, dc, fc, other_q, other_c,
        int(other_q > 0 and other_c > 0), int(len(cq) >= 4 and len(cc) >= 4 and (cq in cc or cc in cq)),
        int(len(tc) == 1), int(".com" in low or "www" in low or "#" in low or bool(re.search(r"\d{7,}", low))),
    ]


def learn_word_lists(q_keys, c_keys, labels, min_count=20):
    """Words present only in the candidate name. `labels`: 1 = true pair, 0 = HARD
    negative (high retrieval score), anything else ignored. 'decoy' = seen in hard
    negatives but (almost) never in true copies; 'filler' = common in true copies."""
    pos, neg = Counter(), Counter()
    npos = nneg = 0
    for qk, ck, y in zip(q_keys, c_keys, labels):
        extra = set(ck.split()) - set(qk.split())
        if y == 1:
            pos.update(extra)
            npos += 1
        elif y == 0:
            neg.update(extra)
            nneg += 1
    decoy = {w for w, c in neg.items() if c >= min_count and pos[w] / max(npos, 1) < 0.05 * c / max(nneg, 1)}
    filler = {w for w, c in pos.items() if c >= min_count and c / max(npos, 1) > 2 * neg[w] / max(nneg, 1) and len(w) > 1}
    return decoy, filler


def diff_matrix(qn, qa, qk, cn, ca, ck, decoy, filler) -> np.ndarray:
    return np.array([diff_row(*r, decoy, filler) for r in zip(qn, qa, qk, cn, ca, ck)], dtype=np.float32).reshape(-1, len(DIFF_FEATURES))


# ---------------------------------------------------------------------------- fast path
# Same values as `diff_row`, but everything that depends on only one record (legal form,
# address numbers, URL flag, token set) is computed once per record — for S2/S3 records at
# index-build time (`record_arrays`) — and token character counts are cached.
from functools import lru_cache  # noqa: E402

_URL = re.compile(r"\d{7,}")


@lru_cache(maxsize=1 << 18)
def _cnt(t: str) -> Counter:
    return Counter(t)


def _near_fast(t: str, pool) -> bool:
    if t in pool:
        return True
    if len(t) < 4:
        return False
    ct = None
    for u in pool:
        if u[:1] == t[:1] and abs(len(u) - len(t)) <= 1:
            if ct is None:
                ct = _cnt(t)
            if sum((ct & _cnt(u)).values()) >= 0.7 * max(len(t), len(u)):
                return True
    return False


def record_info(raw_name: str, raw_addr: str, nk: str):
    low = raw_name.lower()
    url = int(".com" in low or "www" in low or "#" in low or bool(_URL.search(low)))
    return legal_form(raw_name), numbers(raw_addr), nk, url


def diff_row_fast(qi, ci, decoy: set, filler: set) -> list:
    lq, nq, q_nk, _ = qi
    lc, nc, c_nk, url_c = ci
    sq, sc = set(nq), set(nc)
    oq, oc = sq - sc, sc - sq
    if oq and oc:
        trunc = sum(1 for a in oq for b in oc if _related(a, b))
        unrel_q = sum(1 for a in oq if not any(_related(a, b) for b in oc))
        unrel_c = sum(1 for b in oc if not any(_related(a, b) for a in oq))
    else:
        trunc, unrel_q, unrel_c = 0, len(oq), len(oc)
    hq, hc = (nq[0] if nq else ""), (nc[0] if nc else "")
    tq, tc = set(q_nk.split()), set(c_nk.split())
    only_q = [t for t in tq if not _near_fast(t, tc)]
    only_c = [t for t in tc if not _near_fast(t, tq)]
    dq = sum(t in decoy for t in only_q)
    dc = sum(t in decoy for t in only_c)
    fc = sum(t in filler for t in only_c)
    other_q = len(only_q) - dq - sum(t in filler for t in only_q)
    other_c = len(only_c) - dc - fc
    cq, cc = q_nk.replace(" ", ""), c_nk.replace(" ", "")
    return [
        lq, lc, int(lq == lc and lq > 0), int(lq > 0 and lc > 0 and lq != lc), int((lq == 0) != (lc == 0)),
        len(sq & sc), len(oq), len(oc), unrel_q, unrel_c, trunc,
        int(bool(hq) and hq == hc), int(bool(hq) and bool(hc) and _related(hq, hc)), int(bool(hq) and bool(hc) and hq != hc and not _related(hq, hc)),
        len(only_q), len(only_c), dq, dc, fc, other_q, other_c,
        int(other_q > 0 and other_c > 0), int(len(cq) >= 4 and len(cc) >= 4 and (cq in cc or cc in cq)),
        int(len(tc) == 1), url_c,
    ]


def record_arrays(raw_names, raw_addrs):
    """Per-record legal form, URL flag and space-joined address numbers (for the index)."""
    legal = np.array([legal_form(n) for n in raw_names], dtype=np.int8)
    url = np.array([record_info(n, "", "")[3] for n in raw_names], dtype=np.int8)
    nums = [" ".join(numbers(a)) for a in raw_addrs]
    return legal, url, nums
