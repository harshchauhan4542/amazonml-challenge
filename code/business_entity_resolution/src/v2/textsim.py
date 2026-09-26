"""Edit-distance similarities for stage 3 (rapidfuzz, vectorized C++; MIT license).

Stages 1-2 compare records with set overlaps (token / character n-gram Jaccard, TF-IDF
cosine), which ignore character order and are coarse for short names. Edit-distance
scores (Levenshtein, Jaro-Winkler, token-set / token-sort ratios) are the classic
complementary signal for typos and reorderings ("Enganeres" vs "Engineers",
"Private Second Floor Madangir" vs "Second Floor Madangir Private").

Inputs are the v2 normalized views (name key, consonant skeleton, address key) of both
records — the same views the indexes store, so no extra normalization per pair.
"""

from __future__ import annotations

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

TEXT_FEATURES = [
    "rf_name_tset", "rf_name_tsort", "rf_name_jw", "rf_name_lev_nospace", "rf_name_partial",
    "rf_skel_ratio", "rf_addr_tset", "rf_addr_tsort", "rf_cand_nonlatin",
]


def _nospace(xs):
    return [x.replace(" ", "") for x in xs]


def text_features(qn, qs, qa, cn, cs, ca, c_raw_names, workers: int = 1) -> np.ndarray:
    """Pairwise (element i of q vs element i of c) similarity features, shape (P, 9)."""
    if not len(qn):
        return np.zeros((0, len(TEXT_FEATURES)), np.float32)
    cp = lambda a, b, sc: process.cpdist(a, b, scorer=sc, workers=workers)  # noqa: E731
    nonlatin = np.fromiter((any(ord(ch) > 0x24F for ch in s) for s in c_raw_names), dtype=np.float32, count=len(c_raw_names))
    return np.column_stack([
        cp(qn, cn, fuzz.token_set_ratio),
        cp(qn, cn, fuzz.token_sort_ratio),
        cp(qn, cn, JaroWinkler.normalized_similarity) * 100,
        cp(_nospace(qn), _nospace(cn), Levenshtein.normalized_similarity) * 100,
        cp(qn, cn, fuzz.partial_ratio),
        cp(qs, cs, fuzz.ratio),
        cp(qa, ca, fuzz.token_set_ratio),
        cp(qa, ca, fuzz.token_sort_ratio),
        nonlatin,
    ]).astype(np.float32)
