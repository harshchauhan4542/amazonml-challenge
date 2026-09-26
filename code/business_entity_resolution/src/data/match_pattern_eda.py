"""Characterize what true matches actually look like lexically.

This directly informs the blocking-key design (Phase 3/6 of the architecture log):
if true S1<->S2/S3 matches reliably share name/address tokens, character n-grams, or
country, lexical blocking is justified. If a large fraction of true matches share
*no* lexical overlap at all, no amount of TF-IDF tuning will retrieve them and a
semantic channel becomes necessary.

Uses polars (not pandas) because it holds the ~12.5M source rows + 7.6M match edges
comfortably within the ~4-5GB RAM budget on this machine, verified empirically here.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import polars as pl

LEGAL_SUFFIXES = [
    "private limited", "pvt ltd", "pvt. ltd.", "pvt.ltd", "pvt ltd.", "private ltd",
    "limited", "ltd", "llp", "llc", "inc", "incorporated", "corporation", "corp",
    "company", "co", "sarl", "s.a.s", "sas", "plc", "gmbh", "enterprises", "enterprise",
]

SUFFIX_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in sorted(LEGAL_SUFFIXES, key=len, reverse=True)) + r")\b\.?",
    re.IGNORECASE,
)
PUNCT_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)
WS_PATTERN = re.compile(r"\s+")
DIGIT_PATTERN = re.compile(r"\d+")


def normalize_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("&", " and ")
    s = SUFFIX_PATTERN.sub(" ", s)
    s = PUNCT_PATTERN.sub(" ", s)
    s = WS_PATTERN.sub(" ", s).strip()
    return s


def normalize_addr(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = PUNCT_PATTERN.sub(" ", s)
    s = WS_PATTERN.sub(" ", s).strip()
    return s


def char_ngrams(s: str, n: int = 3) -> set[str]:
    s = s.replace(" ", "")
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def load_source(path: Path) -> pl.DataFrame:
    df = pl.read_csv(
        path,
        separator="\t",
        infer_schema=False,
        quote_char=None,
    ).select(["entity_id", "business_name", "business_address", "country"])
    return df.with_columns(pl.all().fill_null(""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-edges", type=int, default=150_000)
    args = parser.parse_args()

    train_dir = args.dataset_root / "train"
    print("[match-eda] loading source1/2/3 ...", flush=True)
    s1 = load_source(train_dir / "train_source1.tsv")
    s2 = load_source(train_dir / "train_source2.tsv")
    s3 = load_source(train_dir / "train_source3.tsv")
    s23 = pl.concat([s2, s3])
    print(f"[match-eda] s1={len(s1)} s2={len(s2)} s3={len(s3)} s23={len(s23)}", flush=True)

    gt = pl.read_csv(train_dir / "train_ground_truth.tsv", separator="\t", infer_schema=False)
    gt = gt.filter(pl.col("matched_entity_ids") != "")
    edges = gt.select(
        pl.col("source1_entity_id"),
        pl.col("matched_entity_ids").str.split(",").alias("mid"),
    ).explode("mid")
    print(f"[match-eda] total positive edges = {len(edges)}", flush=True)

    rng_edges = edges.sample(n=min(args.sample_edges, len(edges)), seed=42)

    joined = (
        rng_edges.join(s1, left_on="source1_entity_id", right_on="entity_id", how="inner")
        .rename({"business_name": "s1_name", "business_address": "s1_addr", "country": "s1_country"})
        .join(s23, left_on="mid", right_on="entity_id", how="inner")
        .rename({"business_name": "s2_name", "business_address": "s2_addr", "country": "s2_country"})
    )
    print(f"[match-eda] joined sample = {len(joined)}", flush=True)

    rows = joined.select(
        ["s1_name", "s1_addr", "s1_country", "s2_name", "s2_addr", "s2_country"]
    ).to_dicts()

    n = len(rows)
    exact_name_match = 0
    exact_norm_name_match = 0
    name_jaccard_sum = 0.0
    name_char3gram_jaccard_sum = 0.0
    addr_norm_jaccard_sum = 0.0
    addr_char3gram_jaccard_sum = 0.0
    country_match = 0
    first_token_match = 0
    name_jaccard_zero = 0
    name_char3gram_jaccard_zero = 0
    both_zero_overlap = 0
    shared_digit_token = 0
    name_prefix4_match = 0

    for r in rows:
        s1n, s1a, s1c = r["s1_name"], r["s1_addr"], r["s1_country"]
        s2n, s2a, s2c = r["s2_name"], r["s2_addr"], r["s2_country"]

        if s1n.strip().lower() == s2n.strip().lower():
            exact_name_match += 1

        n1, n2 = normalize_name(s1n), normalize_name(s2n)
        if n1 == n2 and n1 != "":
            exact_norm_name_match += 1

        t1, t2 = set(n1.split()), set(n2.split())
        nj = jaccard(t1, t2)
        name_jaccard_sum += nj
        if nj == 0.0:
            name_jaccard_zero += 1

        g1, g2 = char_ngrams(n1), char_ngrams(n2)
        ngj = jaccard(g1, g2)
        name_char3gram_jaccard_sum += ngj
        if ngj == 0.0:
            name_char3gram_jaccard_zero += 1

        if nj == 0.0 and ngj == 0.0:
            both_zero_overlap += 1

        a1, a2 = normalize_addr(s1a), normalize_addr(s2a)
        at1, at2 = set(a1.split()), set(a2.split())
        addr_norm_jaccard_sum += jaccard(at1, at2)
        ag1, ag2 = char_ngrams(a1), char_ngrams(a2)
        addr_char3gram_jaccard_sum += jaccard(ag1, ag2)

        if s1c == s2c and s1c != "":
            country_match += 1

        n1_tokens = n1.split()
        n2_tokens = n2.split()
        if n1_tokens and n2_tokens and n1_tokens[0] == n2_tokens[0]:
            first_token_match += 1
        if n1[:4] == n2[:4] and len(n1) >= 4:
            name_prefix4_match += 1

        d1 = set(DIGIT_PATTERN.findall(a1))
        d2 = set(DIGIT_PATTERN.findall(a2))
        if d1 & d2:
            shared_digit_token += 1

    result = {
        "n_pairs_sampled": n,
        "exact_raw_name_match_pct": round(100 * exact_name_match / n, 3),
        "exact_normalized_name_match_pct": round(100 * exact_norm_name_match / n, 3),
        "mean_name_token_jaccard": round(name_jaccard_sum / n, 4),
        "name_token_jaccard_zero_pct": round(100 * name_jaccard_zero / n, 3),
        "mean_name_char3gram_jaccard": round(name_char3gram_jaccard_sum / n, 4),
        "name_char3gram_jaccard_zero_pct": round(100 * name_char3gram_jaccard_zero / n, 3),
        "both_name_signals_zero_overlap_pct": round(100 * both_zero_overlap / n, 3),
        "mean_addr_token_jaccard": round(addr_norm_jaccard_sum / n, 4),
        "mean_addr_char3gram_jaccard": round(addr_char3gram_jaccard_sum / n, 4),
        "country_match_pct": round(100 * country_match / n, 3),
        "name_first_token_match_pct": round(100 * first_token_match / n, 3),
        "name_prefix4_match_pct": round(100 * name_prefix4_match / n, 3),
        "shared_address_digit_token_pct": round(100 * shared_digit_token / n, 3),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "match_pattern_report.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("[match-eda] complete.", flush=True)


if __name__ == "__main__":
    main()
