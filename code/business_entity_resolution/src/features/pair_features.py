"""Pairwise similarity features for (S1 record, candidate record) pairs.

Feature groups are motivated directly by the Phase 3 match-pattern EDA findings
(Entity_Resolution_Architecture.md) rather than assumed a priori — e.g. address
digit-token overlap is included because it was measured at 79.6% on true matches, not
because "address features are generally useful."
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields

from src.utils.text_normalize import char_ngrams, digit_tokens, jaccard, normalize_address, normalize_name

_DIGIT_RE = re.compile(r"\d+")


@dataclass
class PairFeatures:
    # Name features
    name_exact_raw: int
    name_exact_normalized: int
    name_token_jaccard: float
    name_char2_4gram_jaccard: float
    name_char3_5gram_jaccard: float
    name_first_token_match: int
    name_prefix4_match: int
    name_len_diff: int
    name_len_ratio: float
    name_token_count_diff: int
    name_has_ampersand_both: int

    # Address features
    addr_exact_normalized: int
    addr_token_jaccard: float
    addr_char2_4gram_jaccard: float
    addr_digit_token_jaccard: float
    addr_shares_any_digit_token: int
    addr_len_diff: int
    addr_len_ratio: float
    addr_both_empty: int
    addr_one_empty: int

    # Cross / quality features
    country_match: int
    retrieval_score: float  # raw TF-IDF cosine sim if from Channel B, else a channel-specific constant
    from_channel_a: int
    from_channel_b: int
    from_channel_c: int
    s1_name_len: int
    cand_name_len: int


FEATURE_NAMES = [f.name for f in fields(PairFeatures)]


def _safe_ratio(a: int, b: int) -> float:
    lo, hi = min(a, b), max(a, b)
    return lo / hi if hi else 1.0


def compute_pair_features(
    s1_name: str,
    s1_addr: str,
    s1_country: str,
    cand_name: str,
    cand_addr: str,
    cand_country: str,
    retrieval_score: float = 0.0,
    from_channel_a: bool = False,
    from_channel_b: bool = False,
    from_channel_c: bool = False,
) -> PairFeatures:
    n1_raw, n2_raw = s1_name.strip().lower(), cand_name.strip().lower()
    n1, n2 = normalize_name(s1_name), normalize_name(cand_name)
    a1, a2 = normalize_address(s1_addr), normalize_address(cand_addr)

    t1, t2 = set(n1.split()), set(n2.split())
    g1_24, g2_24 = char_ngrams(n1, 2, 4), char_ngrams(n2, 2, 4)
    g1_35, g2_35 = char_ngrams(n1, 3, 5), char_ngrams(n2, 3, 5)

    at1, at2 = set(a1.split()), set(a2.split())
    ag1, ag2 = char_ngrams(a1, 2, 4), char_ngrams(a2, 2, 4)
    d1, d2 = digit_tokens(a1), digit_tokens(a2)

    n1_tokens, n2_tokens = n1.split(), n2.split()

    return PairFeatures(
        name_exact_raw=int(n1_raw == n2_raw),
        name_exact_normalized=int(n1 == n2 and n1 != ""),
        name_token_jaccard=jaccard(t1, t2),
        name_char2_4gram_jaccard=jaccard(g1_24, g2_24),
        name_char3_5gram_jaccard=jaccard(g1_35, g2_35),
        name_first_token_match=int(bool(n1_tokens) and bool(n2_tokens) and n1_tokens[0] == n2_tokens[0]),
        name_prefix4_match=int(len(n1) >= 4 and n1[:4] == n2[:4]),
        name_len_diff=abs(len(n1) - len(n2)),
        name_len_ratio=_safe_ratio(len(n1), len(n2)),
        name_token_count_diff=abs(len(n1_tokens) - len(n2_tokens)),
        name_has_ampersand_both=int("&" in s1_name and "&" in cand_name),
        addr_exact_normalized=int(a1 == a2 and a1 != ""),
        addr_token_jaccard=jaccard(at1, at2),
        addr_char2_4gram_jaccard=jaccard(ag1, ag2),
        addr_digit_token_jaccard=jaccard(d1, d2),
        addr_shares_any_digit_token=int(bool(d1 & d2)),
        addr_len_diff=abs(len(a1) - len(a2)),
        addr_len_ratio=_safe_ratio(len(a1), len(a2)),
        addr_both_empty=int(a1 == "" and a2 == ""),
        addr_one_empty=int((a1 == "") != (a2 == "")),
        country_match=int(s1_country == cand_country and s1_country != ""),
        retrieval_score=retrieval_score,
        from_channel_a=int(from_channel_a),
        from_channel_b=int(from_channel_b),
        from_channel_c=int(from_channel_c),
        s1_name_len=len(n1),
        cand_name_len=len(n2),
    )


def compute_pair_features_batch(pending: list[tuple]) -> list[dict]:
    """Worker-process entry point for `concurrent.futures.ProcessPoolExecutor`.

    Each element of `pending` is
    `(s1_name, s1_addr, s1_country, cand_name, cand_addr, cand_country, score, from_a,
    from_b, from_c)` — plain picklable primitives only, never the (large, expensive to
    pickle) blocking index. Feature computation is pure-Python string/set work that
    does not release the GIL, so this is CPU-bound and benefits from real process
    parallelism (not threads) across the machine's idle cores. Returns a list of
    feature dicts in the same order as `pending`.
    """
    out = []
    for s1n, s1a, s1c, cn, ca, cc, score, fa, fb, fc in pending:
        feats = compute_pair_features(s1n, s1a, s1c, cn, ca, cc, retrieval_score=score, from_channel_a=fa, from_channel_b=fb, from_channel_c=fc)
        out.append({name: getattr(feats, name) for name in FEATURE_NAMES})
    return out
