"""v2 test inference: v2 blocking (+ seed expansion) -> similarity + difference features
-> stage-1 LightGBM -> group/context features -> stage-2 model(s) -> decision rule
-> candidate_pairs.tsv + matching_results.tsv.

    python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.utils.config import ARTIFACTS_DIR, OUTPUT_DIR  # noqa: E402
from src.v2 import index as v2index  # noqa: E402
from src.v2.build_pairs import EXPAND, K, cap_candidates  # noqa: E402
from src.v2.candgen import CountryIndex, generate  # noqa: E402
from src.v2.context import context_features  # noqa: E402
from src.v2.diff_features import DIFF_FEATURES, diff_row_fast, record_info  # noqa: E402
from src.v2.features import build_features  # noqa: E402
from src.v2.normalize import learn_country_profile, name_key  # noqa: E402
from src.v2.stack import decide, group_features  # noqa: E402

MODELS = ARTIFACTS_DIR / "v2_models"
TASK = 500
CASCADE = 15
TAB, NL = "\t", "\n"
_W: dict = {}


class _Model:
    """LightGBM text model scored by the numba kernel (bit-identical probabilities, ~3x
    faster — see src/inference/fastfeat.py); falls back to LightGBM for model shapes the
    kernel does not support."""

    def __init__(self, path: Path):
        from src.inference.fastfeat import load_gbm

        try:
            self.arrays = load_gbm(path)
            self.booster = None
        except ValueError:
            import lightgbm as lgb

            self.arrays = None
            self.booster = lgb.Booster(model_file=str(path))

    def predict(self, X):
        if self.booster is not None:
            return self.booster.predict(X, num_threads=1)
        from src.inference.fastfeat import gbm_predict_fast

        out = np.empty(len(X), dtype=np.float64)
        gbm_predict_fast(np.ascontiguousarray(X, dtype=np.float32), *self.arrays, out, 512)
        return out


def _load_models():
    fin = json.loads((MODELS / "final.json").read_text())
    words = json.loads((ARTIFACTS_DIR / "v2_pairs" / "word_lists.json").read_text())
    s1 = _Model(MODELS / "stage1.txt")
    s2 = []
    for k in fin["members"]:
        iso = MODELS / f"stage2_{k}.iso.npz"
        s2.append((_Model(MODELS / f"stage2_{k}.txt"), np.load(iso) if fin["ensemble"] else None))
    cap = json.loads((ARTIFACTS_DIR / "v2_pairs" / "meta.json").read_text())["cap"]
    s3j = MODELS / "stage3.json"
    s3_text = bool(json.loads(s3j.read_text()).get("text_features")) if s3j.exists() else False
    return {"s1": s1, "s2": s2, "rule": tuple(fin["rule"]), "decoy": set(words["decoy"]), "filler": set(words["filler"]),
            "cap": cap, "s3_text": s3_text}


def country_decoy_words(country: str) -> set[str]:
    """The country's own name, taken from the data's `country` column, is a decoy word
    (training learned "india" as one from labels: decoys append the country name, e.g.
    "X India Pvt Ltd"). Applied to every country; no per-country lists."""
    from src.v2.normalize import _base

    return {t for t in _base(country).split() if len(t) > 2}


def _task(args):
    cdir, ids, names, addrs = args
    if "m" not in _W:
        _W["m"] = _load_models()
    M = _W["m"]
    ix = _W.get(cdir)
    if ix is None:
        for k in [k for k in _W if k != "m"]:
            del _W[k]  # also drops the previous country's legal/url arrays
        ix = _W[cdir] = CountryIndex(Path(cdir))
    nq = len(ids)
    pq_ptr, rows, sims, chan = cap_candidates(*generate(ix, names, addrs, K, EXPAND), M["cap"])
    P = len(rows)
    if P:
        X = build_features(ix, pq_ptr, rows, sims, chan, names, addrs)
        grp = np.repeat(np.arange(nq), np.diff(pq_ptr))
        rl = rows.tolist()
        qinfo = [record_info(n, a, name_key(n)) for n, a in zip(names, addrs)]
        if "legal" not in _W:
            _W["legal"] = np.load(Path(cdir) / "legal.npy", mmap_mode="r")
            _W["url"] = np.load(Path(cdir) / "url.npy", mmap_mode="r")
        legal, url = _W["legal"], _W["url"]
        cinfo: dict = {}
        D = np.empty((P, len(DIFF_FEATURES)), np.float32)
        dec, fil = M["decoy"] | country_decoy_words(Path(cdir).name), M["filler"]
        for p, (q, r) in enumerate(zip(grp.tolist(), rl)):
            ci = cinfo.get(r)
            if ci is None:
                nums = ix.text("nums", r)
                ci = cinfo[r] = (int(legal[r]), nums.split() if nums else [], ix.text("name_key", r), int(url[r]))
            D[p] = diff_row_fast(qinfo[q], ci, dec, fil)
        X1 = np.hstack([X, D])
        p1 = M["s1"].predict(X1)
        # Cascade: only each query's CASCADE best candidates by stage-1 probability go on to
        # stage 2 — these are the candidates written to candidate_pairs.tsv (the exact set the
        # final model scores). Top-15 kept 100% of retrieved true pairs on the holdout.
        keep = _top_per_group(p1, pq_ptr, CASCADE)
        X1, p1, rows = X1[keep], p1[keep], rows[keep]
        counts = np.diff(pq_ptr)
        counts = np.minimum(counts, CASCADE)
        pq_ptr = np.zeros(nq + 1, dtype=np.int64)
        np.cumsum(counts, out=pq_ptr[1:])
        grp = np.repeat(np.arange(nq), counts)
        X2 = np.hstack([X1, group_features(p1, grp, nq), context_features(ix, pq_ptr, rows, p1)])
        ps = []
        for booster, iso in M["s2"]:
            p = booster.predict(X2)
            ps.append(np.interp(p, iso["x"], iso["y"]) if iso is not None else p)
        p2 = np.mean(ps, axis=0)
        ents = [ix.entity_id(r) for r in rows.tolist()]
        P = len(rows)
        T = None
        if M["s3_text"]:
            from src.v2.stage3 import pair_text_features

            T = pair_text_features(ix, grp, rows, names, addrs, workers=1)
    cand_lines = []
    for q in range(nq):
        a, b = (pq_ptr[q], pq_ptr[q + 1]) if P else (0, 0)
        cand_lines.append(ids[q] + TAB + (",".join(ents[a:b]) if b > a else "") + NL)
    if not P:
        return "".join(cand_lines), ids, np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32), None
    return ("".join(cand_lines), ids, grp.astype(np.int32), rows.astype(np.int64), p1.astype(np.float32), p2.astype(np.float32), T)


def _top_per_group(score, ptr, k):
    keep = []
    for q in range(len(ptr) - 1):
        a, b = ptr[q], ptr[q + 1]
        if b - a <= k:
            keep.append(np.arange(a, b))
        else:
            keep.append(a + np.sort(np.argsort(-score[a:b], kind="stable")[:k]))
    return np.concatenate(keep) if keep else np.zeros(0, np.int64)


def resolve(grp, rows, p2, n_s1, rule, margin):
    """Decision rule per S1, then the one-owner constraint: every S2/S3 record belongs to at
    most one S1 entity (verified on the whole train ground truth), so a record predicted for
    several S1 entities is kept only for those within `margin` of its best p2 (None = off)."""
    t, alpha, tl = rule
    pred = decide(p2, grp, n_s1, t, alpha, tl)
    if margin is not None and pred.any():
        idx = np.nonzero(pred)[0]
        r = rows[idx]
        best = {}
        for i, rr in zip(idx.tolist(), r.tolist()):
            if p2[i] > best.get(rr, -1.0):
                best[rr] = p2[i]
        for i, rr in zip(idx.tolist(), r.tolist()):
            if p2[i] < best[rr] - margin:
                pred[i] = False
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "v2_cache" / "test")
    ap.add_argument("--prefix", type=str, default="test")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--limit", type=int, default=None, help="S1 queries per country (smoke tests)")
    ap.add_argument("--countries", type=str, default=None)
    ap.add_argument("--ids-file", type=Path, default=None, help="only these S1 entity ids (one per line)")
    ap.add_argument("--dump", type=Path, default=None, help="save per-country (s1, row, p1, p2) arrays here")
    ap.add_argument("--calibrate", type=str, default=None,
                    help="comma-separated countries without training labels (e.g. France): threshold matched to the other countries' predicted match rate")
    ap.add_argument("--stage3", action="store_true", help="apply the stage-3 competition model (artifacts/v2_models/stage3.*)")
    ap.add_argument("--assign-margin", type=float, default=None,
                    help="one-owner constraint: keep a record only for S1s within this p2 margin of its best claimant")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)  # noqa: E731

    rd = lambda f: pl.read_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    sc = lambda f: pl.scan_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s1 = rd(f"{args.prefix}_source1.tsv")
    if args.ids_file:
        s1 = s1.filter(pl.col("entity_id").is_in(args.ids_file.read_text().split()))
    if args.limit:
        s1 = s1.filter(pl.int_range(pl.len()).over("country") < args.limit)
    s23 = pl.concat([sc(f"{args.prefix}_source2.tsv"), sc(f"{args.prefix}_source3.tsv")])
    counts = dict(s23.group_by("country").len().collect().iter_rows())
    countries = s1["country"].unique().to_list()
    if args.countries:
        countries = [c for c in countries if c in args.countries.split(",")]
    # Countries without training labels are detected from the data (not named in code):
    # they get a label-free vocabulary profile and prior-matched thresholds, and are
    # processed last so the trained countries provide the reference rates.
    train_countries = set(np.load(ARTIFACTS_DIR / "v2_pairs" / "train.npz")["ent_country"].tolist())
    calib = {c for c in countries if c not in train_countries} | set(filter(None, (args.calibrate or "").split(",")))
    log(f"training countries {sorted(train_countries)}; unseen (label-free handling): {sorted(calib)}")
    countries = sorted(countries, key=lambda c: c in calib)
    ref_matches = ref_s1 = ref_empty = 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fc = open(args.out_dir / "candidate_pairs.tsv", "w", encoding="utf-8", newline=NL)
    fm = open(args.out_dir / "matching_results.tsv", "w", encoding="utf-8", newline=NL)
    fc.write("source1_entity_id" + TAB + "candidate_entity_ids" + NL)
    fm.write("source1_entity_id" + TAB + "matched_entity_ids" + NL)
    n_pairs = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for country in countries:
            cdir = args.cache_dir / country
            q = s1.filter(pl.col("country") == country)
            ids, names, addrs = q["entity_id"].to_list(), q["business_name"].to_list(), q["business_address"].to_list()
            profile = learn_country_profile(names) if country in calib else None
            if profile is not None:
                log(f"[{country}] learned profile (label-free): {profile}")
            if not v2index.is_ready(cdir, counts[country]) or v2index.load_profile(cdir) != profile:
                log(f"building v2 index for {country} ({counts[country]} records)")
                if cdir.exists():
                    import shutil

                    shutil.rmtree(cdir)
                c = s23.filter(pl.col("country") == country).collect()
                v2index.build_country(cdir, c["entity_id"].to_list(), c["business_name"].to_list(),
                                      c["business_address"].to_list(), pool, log=log, profile=profile)
                del c
            v2index.ensure_extras(cdir, pool)
            v2index.ensure_diff_extras(cdir, pool)
            _prewarm(cdir)
            keys = list(pool.map(_keys, [names[a : a + 100_000] for a in range(0, len(names), 100_000)]))
            keys = [k for part in keys for k in part]
            order = sorted(range(len(ids)), key=keys.__getitem__)  # repeated names share a task
            tasks = [(str(cdir), [ids[i] for i in order[a : a + TASK]], [names[i] for i in order[a : a + TASK]],
                      [addrs[i] for i in order[a : a + TASK]]) for a in range(0, len(order), TASK)]
            done = 0
            c_ids, c_grp, c_rows, c_p1, c_p2, c_T = [], [], [], [], [], []
            base = 0
            for ti, (ct, tids, grp, rws, p1, p2, T) in enumerate(pool.map(_task, tasks), 1):
                fc.write(ct)
                c_ids.extend(tids)
                c_grp.append(grp + base)
                c_rows.append(rws)
                c_p1.append(p1)
                c_p2.append(p2)
                if T is not None:
                    c_T.append(T)
                base += len(tids)
                n_pairs += len(rws)
                done += len(tids)
                if ti % 40 == 0:
                    log(f"[{country}] {done}/{len(ids)} queries, {n_pairs} pairs")
            grp, rws = np.concatenate(c_grp), np.concatenate(c_rows)
            p1, p2 = np.concatenate(c_p1), np.concatenate(c_p2)
            if args.dump:
                args.dump.mkdir(parents=True, exist_ok=True)
                extra = {"T": np.concatenate(c_T)} if c_T else {}
                np.savez(args.dump / f"{country}.npz", s1=np.array(c_ids), grp=grp, rows=rws, p1=p1, p2=p2, **extra)
            rule = tuple(json.loads((MODELS / "final.json").read_text())["rule"])
            score = p2
            if args.stage3:
                # stage 3: competition between S1 entities for the same record (src/v2/stage3.py)
                import lightgbm as lgb

                from src.v2.stage3 import features as s3_features

                s3 = json.loads((MODELS / "stage3.json").read_text())
                F3 = s3_features(grp, rws, p1, p2)
                if s3.get("text_features"):
                    F3 = np.hstack([F3, np.concatenate(c_T)])
                score = lgb.Booster(model_file=str(MODELS / "stage3.txt")).predict(F3)
                rule = tuple(s3["rule"])
            n = len(c_ids)
            pred = resolve(grp, rws, score, n, rule, args.assign_margin)
            if country in calib and ref_s1:
                # Prior matching for a country without labels: the generator gives every
                # country the same match structure (train: 3.46 true matches/S1 and 5.6%
                # singletons in BOTH US and India). Two monotone knobs are set so this
                # country's predictions have the same (a) share of S1 with no match and
                # (b) matches per S1 as the model predicts on the trained countries:
                #   t_top: an S1 gets no match unless its best score reaches t_top,
                #   t:     pair threshold. Stricter settings drop the weakest predictions.
                gmax = np.zeros(n)
                np.maximum.at(gmax, grp, score)
                t_empty, t_match = ref_empty / ref_s1, ref_matches / ref_s1

                def run(t, t_top):
                    r2 = (t, rule[1], min(rule[2], t))
                    return resolve(grp, rws, score, n, r2, args.assign_margin) & (gmax[grp] >= t_top)

                def empty_share(pr):
                    return 1.0 - np.unique(grp[pr]).size / n

                before = (pred.sum() / n, empty_share(pred))
                t_top = 0.0
                if before[1] < t_empty:
                    lo, hi = 0.0, 1.0
                    for _ in range(25):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if empty_share(run(rule[0], mid)) < t_empty else (lo, mid)
                    t_top = hi
                t = rule[0]
                if run(t, t_top).sum() / n > t_match:
                    lo, hi = rule[0], 0.999
                    for _ in range(25):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if run(mid, t_top).sum() / n > t_match else (lo, mid)
                    t = hi
                pred = run(t, t_top)
                log(f"[{country}] calibrated t={t:.3f} t_top={t_top:.3f}: matches/S1 {before[0]:.3f}->{pred.sum()/n:.3f} "
                    f"(target {t_match:.3f}), empty {before[1]:.3f}->{empty_share(pred):.3f} (target {t_empty:.3f})")
            elif country not in calib:
                ref_matches += int(pred.sum())
                ref_s1 += n
                ref_empty += n - np.unique(grp[pred]).size
            ix = CountryIndex(cdir)
            matched: list[list[str]] = [[] for _ in c_ids]
            for i in np.nonzero(pred)[0].tolist():
                matched[grp[i]].append(ix.entity_id(int(rws[i])))
            fm.writelines(e + TAB + ",".join(m) + NL for e, m in zip(c_ids, matched))
            log(f"[{country}] matches: {int(pred.sum())} pairs, {sum(1 for m in matched if m)} S1 with >=1 match")
            log(f"[{country}] done ({len(ids)} queries)")
    fc.close()
    fm.close()
    log(f"COMPLETE: {len(s1)} S1 entities, {n_pairs} pairs -> {args.out_dir}")


def _prewarm(cdir: Path) -> None:
    """Sequentially read the country's index files so workers do not fault them in at
    random (same fix as Phase 15)."""
    buf = bytearray(64 << 20)
    for f in sorted(cdir.rglob("*.npy")):
        with open(f, "rb", buffering=0) as fh:
            while fh.readinto(buf):
                pass


def _keys(names):
    return [name_key(x) for x in names]


if __name__ == "__main__":
    main()
