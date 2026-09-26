"""Exploratory data audit for the Amazon ML Challenge 2026 business-entity dataset.

Run standalone: python -m src.data.eda --dataset-root ../../dataset --out ../../reports

Processes one source file at a time and frees memory between files, because the raw
TSVs are large enough (up to ~5.3M rows / ~500MB each) that holding several as pandas
DataFrames simultaneously is not safe on an 8GB-class machine.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F),
    "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F),
    "gujarati": (0x0A80, 0x0AFF),
    "oriya": (0x0B00, 0x0B7F),
    "latin_extended": (0x00C0, 0x024F),  # accented French/Euro chars
}


def detect_scripts(text: str) -> set[str]:
    found = set()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                found.add(name)
    return found


def load_source(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        na_filter=False,
        engine="c",
        quoting=3,  # csv.QUOTE_NONE — commas inside addresses are fine, tabs delimit
    )
    return df


def audit_source_file(path: Path, tag: str) -> dict:
    df = load_source(path)
    n = len(df)

    name = df["business_name"]
    addr = df["business_address"]
    country = df["country"]

    empty_name = int((name.str.len() == 0).sum())
    empty_addr = int((addr.str.len() == 0).sum())
    empty_country = int((country.str.len() == 0).sum())

    name_len = name.str.len()
    addr_len = addr.str.len()

    dup_ids = int(df["entity_id"].duplicated().sum())
    exact_dup_name_addr = int(df.duplicated(subset=["business_name", "business_address"]).sum())

    country_counts = country.value_counts().head(10).to_dict()

    # Sample for expensive per-row unicode/script scan — full 5M-row scan is slow in
    # pure Python; a 60k stratified-by-country sample is enough to characterize script
    # prevalence with tight confidence intervals given millions of rows.
    sample_n = min(60_000, n)
    sample = df.sample(n=sample_n, random_state=42)
    script_counter: Counter[str] = Counter()
    has_digit = 0
    has_url = 0
    has_ampersand = 0
    url_re = re.compile(r"(https?://|www\.|\.com|\.in|\.org)\b", re.IGNORECASE)
    for nm in sample["business_name"]:
        scripts = detect_scripts(nm)
        if scripts:
            script_counter.update(scripts)
        if any(c.isdigit() for c in nm):
            has_digit += 1
        if url_re.search(nm):
            has_url += 1
        if "&" in nm:
            has_ampersand += 1

    legal_suffix_re = re.compile(
        r"\b(inc|llc|ltd|limited|corp|corporation|pvt|private|llp|co|company|sarl|s\.a\.s|plc|gmbh)\b\.?",
        re.IGNORECASE,
    )
    suffix_hits = int(sample["business_name"].str.contains(legal_suffix_re).sum())

    result = {
        "tag": tag,
        "path": str(path),
        "n_rows": n,
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "duplicate_entity_ids": dup_ids,
        "exact_duplicate_name_address_rows": exact_dup_name_addr,
        "empty_business_name": empty_name,
        "empty_business_address": empty_addr,
        "empty_country": empty_country,
        "empty_business_name_pct": round(100 * empty_name / n, 4),
        "empty_business_address_pct": round(100 * empty_addr / n, 4),
        "empty_country_pct": round(100 * empty_country / n, 4),
        "name_len_stats": {
            "mean": round(float(name_len.mean()), 2),
            "median": float(name_len.median()),
            "p95": float(name_len.quantile(0.95)),
            "max": int(name_len.max()),
            "min": int(name_len.min()),
        },
        "addr_len_stats": {
            "mean": round(float(addr_len.mean()), 2),
            "median": float(addr_len.median()),
            "p95": float(addr_len.quantile(0.95)),
            "max": int(addr_len.max()),
            "min": int(addr_len.min()),
        },
        "country_value_counts_top10": country_counts,
        "n_distinct_countries": int(country.nunique()),
        "sample_size_for_script_scan": sample_n,
        "script_prevalence_pct_of_sample": {
            k: round(100 * v / sample_n, 3) for k, v in script_counter.items()
        },
        "pct_names_with_digit": round(100 * has_digit / sample_n, 3),
        "pct_names_with_url_pattern": round(100 * has_url / sample_n, 3),
        "pct_names_with_ampersand": round(100 * has_ampersand / sample_n, 3),
        "pct_names_with_legal_suffix": round(100 * suffix_hits / sample_n, 3),
        "example_rows": df.sample(n=min(8, n), random_state=1)[
            ["entity_id", "business_name", "business_address", "country"]
        ].to_dict("records"),
    }

    del df, sample
    gc.collect()
    return result


def audit_ground_truth(path: Path) -> dict:
    df = pd.read_csv(path, sep="\t", dtype=str, na_filter=False, quoting=3)
    n = len(df)
    match_lists = df["matched_entity_ids"].apply(lambda s: [] if s == "" else s.split(","))
    n_matches = match_lists.apply(len)

    n_singletons = int((n_matches == 0).sum())
    n_one = int((n_matches == 1).sum())
    n_multi = int((n_matches > 1).sum())

    all_ids = [mid for lst in match_lists for mid in lst]
    n_s2 = sum(1 for i in all_ids if i.startswith("S2-"))
    n_s3 = sum(1 for i in all_ids if i.startswith("S3-"))

    dup_within_row = int(match_lists.apply(lambda lst: len(lst) != len(set(lst))).sum())
    dup_s1_rows = int(df["source1_entity_id"].duplicated().sum())

    result = {
        "n_rows": n,
        "n_singletons": n_singletons,
        "n_singletons_pct": round(100 * n_singletons / n, 3),
        "n_exactly_one_match": n_one,
        "n_multi_match": n_multi,
        "n_multi_match_pct": round(100 * n_multi / n, 3),
        "match_count_stats": {
            "mean": round(float(n_matches.mean()), 4),
            "max": int(n_matches.max()),
            "p95": float(n_matches.quantile(0.95)),
            "p99": float(n_matches.quantile(0.99)),
        },
        "total_match_edges": len(all_ids),
        "total_s2_matches": n_s2,
        "total_s3_matches": n_s3,
        "rows_with_duplicate_ids_within_list": dup_within_row,
        "duplicate_source1_id_rows": dup_s1_rows,
        "match_count_distribution_top15": n_matches.value_counts().sort_index().head(15).to_dict(),
    }
    del df, match_lists, n_matches
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    files = [
        ("train_source1", args.dataset_root / "train" / "train_source1.tsv"),
        ("train_source2", args.dataset_root / "train" / "train_source2.tsv"),
        ("train_source3", args.dataset_root / "train" / "train_source3.tsv"),
        ("test_source1", args.dataset_root / "test" / "test_source1.tsv"),
        ("test_source2", args.dataset_root / "test" / "test_source2.tsv"),
        ("test_source3", args.dataset_root / "test" / "test_source3.tsv"),
    ]

    for tag, path in files:
        print(f"[eda] auditing {tag} ({path}) ...", flush=True)
        report[tag] = audit_source_file(path, tag)
        print(f"[eda] done {tag}: {report[tag]['n_rows']} rows", flush=True)
        with open(args.out / "eda_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print("[eda] auditing ground truth ...", flush=True)
    report["train_ground_truth"] = audit_ground_truth(
        args.dataset_root / "train" / "train_ground_truth.tsv"
    )
    with open(args.out / "eda_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("[eda] complete.", flush=True)


if __name__ == "__main__":
    main()
