"""Stage 3: competition between S1 entities for the same S2/S3 record.

Every S2/S3 record belongs to at most one S1 entity (verified on the whole train ground
truth: 0 of 7.64M matched records are shared), and 53% of our holdout false matches are
records that truly belong to *another* S1 entity. Stages 1-2 score each (S1, candidate) pair
without knowing which other S1 entities also want that record. Stage 3 adds that
bipartite information — a cheap, hand-built form of message passing on the S1<->S2/S3
candidate graph — on top of the stage-1/2 probabilities, after a whole country has been
scored.

Train/eval (needs `infer.py --dump` over ALL train S1 so every competitor is present):

    python -m src.v2.stage3 --dump artifacts/v2_trainpass/dump
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from src.utils.config import ARTIFACTS_DIR, TRAIN_DIR  # noqa: E402

STAGE3_FEATURES = [
    "p1", "p2", "g_max", "g_ratio", "g_rank", "g_second", "g_n05",
    "c_max_other_p2", "c_max_other_p1", "c_n_other05", "c_margin", "c_is_best", "c_n_claims",
]


def _seg_top2(key, val):
    """Per segment of equal `key` (key sorted), the largest and second-largest `val` and
    the index of the largest; returns arrays aligned to the input order."""
    order = np.lexsort((-val, key))
    k, v = key[order], val[order]
    start = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    seg = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(k)]))
    top1 = v[start]
    has2 = np.diff(np.r_[start, len(k)]) > 1
    top2 = np.where(has2, v[np.minimum(start + 1, len(k) - 1)], -1.0)
    pos = np.arange(len(k)) - start[seg]
    out_top1 = np.empty(len(k))
    out_top2 = np.empty(len(k))
    out_pos = np.empty(len(k), np.int64)
    out_n = np.empty(len(k), np.int64)
    out_top1[order] = top1[seg]
    out_top2[order] = top2[seg]
    out_pos[order] = pos
    out_n[order] = np.diff(np.r_[start, len(k)])[seg]
    return out_top1, out_top2, out_pos, out_n


def features(grp, rows, p1, p2) -> np.ndarray:
    p1 = p1.astype(np.float64)
    p2 = p2.astype(np.float64)
    g_top1, g_top2, g_pos, _ = _seg_top2(grp, p2)
    g_n05 = np.bincount(grp, weights=p2 >= 0.5)[grp]
    c_top1, c_top2, c_pos, c_n = _seg_top2(rows, p2)
    is_best = c_pos == 0
    max_other_p2 = np.where(is_best, np.maximum(c_top2, 0.0), c_top1)
    # best other claimant by p1: same trick on p1
    c1_top1, c1_top2, c1_pos, _ = _seg_top2(rows, p1)
    max_other_p1 = np.where(c1_pos == 0, np.maximum(c1_top2, 0.0), c1_top1)
    ge = (p2 >= 0.5).astype(np.float64)
    order = np.argsort(rows, kind="stable")
    r_sorted = rows[order]
    start = np.r_[0, np.nonzero(np.diff(r_sorted))[0] + 1]
    seg_sum = np.add.reduceat(ge[order], start) if len(order) else np.zeros(0)
    seg_of = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(order)]))
    n05 = np.empty(len(rows))
    n05[order] = seg_sum[seg_of]
    n_other05 = n05 - ge
    return np.column_stack([
        p1, p2, g_top1, p2 / np.maximum(g_top1, 1e-9), g_pos, np.maximum(g_top2, 0.0), g_n05,
        max_other_p2, max_other_p1, n_other05, p2 - max_other_p2, is_best.astype(np.float64), c_n - 1,
    ]).astype(np.float32)


# ------------------------------------------------------------------------------------ training
def _load_split(dump: Path):
    import polars as pl

    from src.v2.candgen import CountryIndex

    gt = pl.read_csv(TRAIN_DIR / "train_ground_truth.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    truth = {a: set(x for x in m.split(",") if x) for a, m in gt.iter_rows()}
    parts = []
    for f in sorted(dump.glob("*.npz")):
        d = np.load(f)
        ix = CountryIndex(ARTIFACTS_DIR / "v2_cache" / "train" / f.stem)
        parts.append((f.stem, d, ix))
    return truth, parts


def _entity_f05(pred, y, group, ntrue):
    G = len(ntrue)
    npred = np.bincount(group, weights=pred, minlength=G)
    tp = np.bincount(group, weights=pred & (y == 1), minlength=G)
    f = np.zeros(G)
    single = ntrue == 0
    f[single] = npred[single] == 0
    m = (~single) & (tp > 0)
    p, r = tp[m] / npred[m], tp[m] / ntrue[m]
    f[m] = 1.25 * p * r / (0.25 * p + r)
    return f


def _query_views(names, addrs):
    from src.v2.normalize import addr_key, name_key, name_skel

    nk = [name_key(x) for x in names]
    return nk, [name_skel(x) for x in nk], [addr_key(x) for x in addrs]


def pair_text_features(ix, grp, rows, s1_names, s1_addrs, workers=1):
    """Text features for pairs (S1 grp[i], index row rows[i]) of one country."""
    from src.v2.textsim import text_features

    uq = np.unique(grp)
    qn, qs, qa = _query_views([s1_names[i] for i in uq], [s1_addrs[i] for i in uq])
    pos = {int(q): k for k, q in enumerate(uq)}
    at = [pos[int(q)] for q in grp.tolist()]
    rl = rows.tolist()
    return text_features([qn[k] for k in at], [qs[k] for k in at], [qa[k] for k in at],
                         [ix.text("name_key", r) for r in rl], [ix.text("skel", r) for r in rl],
                         [ix.text("addr_key", r) for r in rl], [ix.text("raw_names", r) for r in rl], workers=workers)


def main() -> None:
    import lightgbm as lgb
    import polars as pl
    from sklearn.model_selection import GroupKFold

    from src.v2.stack import decide, macro_f05_pred, tune
    from src.v2.textsim import TEXT_FEATURES

    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, default=ARTIFACTS_DIR / "v2_trainpass" / "dump")
    ap.add_argument("--n-train-s1", type=int, default=300_000)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)  # noqa: E731

    truth, parts = _load_split(args.dump)
    s1raw = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    raw = {e: (n, a) for e, n, a in zip(s1raw["entity_id"], s1raw["business_name"], s1raw["business_address"])}
    in_sample = set(np.load(ARTIFACTS_DIR / "v2_pairs" / "train.npz")["entity"].tolist())
    holdout = set(np.load(ARTIFACTS_DIR / "v2_pairs" / "val.npz")["entity"].tolist())
    rule = tuple(json.loads((ARTIFACTS_DIR / "v2_models" / "final.json").read_text())["rule"])
    rng = np.random.default_rng(0)

    B = {k: {"X": [], "T": [], "y": [], "g": [], "nt": [], "p2": [], "ctry": [], "addr_empty": []} for k in ("tr", "ho")}
    off = {"tr": 0, "ho": 0}
    for country, d, ix in parts:
        s1 = d["s1"]
        grp, rows, p1, p2 = d["grp"], d["rows"], d["p1"], d["p2"]
        F = features(grp, rows, p1, p2)
        is_ho = np.array([e in holdout for e in s1])
        eligible = np.array([(e not in in_sample) and (e not in holdout) for e in s1])
        pick = np.zeros(len(s1), bool)
        cand = np.nonzero(eligible)[0]
        share = args.n_train_s1 * len(s1) / sum(len(p[1]["s1"]) for p in parts)
        pick[rng.choice(cand, size=min(len(cand), int(share)), replace=False)] = True
        names = [raw[e][0] for e in s1.tolist()]
        addrs = [raw[e][1] for e in s1.tolist()]
        for sel, k in ((pick, "tr"), (is_ho, "ho")):
            gi = np.nonzero(sel)[0]
            remap = -np.ones(len(s1), np.int64)
            remap[gi] = np.arange(len(gi))
            m = remap[grp] >= 0
            ents = [ix.entity_id(int(r)) for r in rows[m].tolist()]
            s1_of = s1[grp[m]]
            b = B[k]
            b["X"].append(F[m])
            b["T"].append(pair_text_features(ix, grp[m], rows[m], names, addrs, workers=-1))
            b["y"].append(np.array([e in truth.get(a, ()) for a, e in zip(s1_of.tolist(), ents)], np.int8))
            b["g"].append(remap[grp[m]] + off[k])
            b["nt"].append(np.array([len(truth.get(a, ())) for a in s1[gi].tolist()]))
            b["p2"].append(p2[m])
            b["ctry"].append(np.full(len(gi), country))
            b["addr_empty"].append(np.array([not addrs[i].strip() for i in gi.tolist()]))
            off[k] += len(gi)
        log(f"{country}: {len(s1)} S1 in dump, stage-3 train S1 {int(pick.sum())}, holdout S1 {int(is_ho.sum())}")

    cat = {k: {f: np.concatenate(v) for f, v in B[k].items()} for k in B}
    tr, ho = cat["tr"], cat["ho"]
    X, T, y, g, nt = tr["X"], tr["T"], tr["y"], tr["g"], tr["nt"]
    Xh, Th, yh, gh, nth, p2h = ho["X"], ho["T"], ho["y"], ho["g"], ho["nt"], ho["p2"]
    log(f"stage-3 train pairs {len(y)} ({y.mean():.3f} pos), holdout pairs {len(yh)}, holdout S1 {len(nth)}")
    base = macro_f05_pred(decide(p2h, gh, len(nth), *rule), yh, gh, nth)
    log(f"HOLDOUT baseline (stage 2 + rule, top-15 cascade): {base:.4f}")

    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=14, seed=3)
    results = {}
    for name, A, Ah, feats in (("competition", X, Xh, STAGE3_FEATURES),
                                ("competition+text", np.hstack([X, T]), np.hstack([Xh, Th]), STAGE3_FEATURES + TEXT_FEATURES)):
        oof = np.zeros(len(y))
        its = []
        for trn, va in GroupKFold(5).split(A, y, g):
            mdl = lgb.train(params, lgb.Dataset(A[trn], y[trn]), 3000, valid_sets=[lgb.Dataset(A[va], y[va])],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
            oof[va] = mdl.predict(A[va], num_iteration=mdl.best_iteration)
            its.append(mdl.best_iteration)
        f_cv, rule3 = tune(oof, y, g, nt, lows=(1.0,))
        mdl = lgb.train(params, lgb.Dataset(A, y), int(np.mean(its) * 1.1))
        p3h = mdl.predict(Ah)
        hold = macro_f05_pred(decide(p3h, gh, len(nth), *rule3), yh, gh, nth)
        results[name] = (f_cv, hold, rule3, mdl, feats, p3h)
        log(f"stage 3 [{name}]: 5-fold CV {f_cv:.4f}  HOLDOUT {hold:.4f}  rule {rule3}")

    best = max(results, key=lambda k: results[k][0])  # chosen by CV, not by holdout
    f_cv, hold, rule3, mdl, feats, p3h = results[best]
    log(f"chosen: {best} (CV {f_cv:.4f}, holdout {hold:.4f}, stage-2 baseline {base:.4f})")
    out = ARTIFACTS_DIR / "v2_models"
    mdl.save_model(str(out / "stage3.txt"))
    (out / "stage3.json").write_text(json.dumps({"features": feats, "text_features": best.endswith("text"),
                                                 "rule": list(rule3), "cv_f05": f_cv, "holdout_f05": hold,
                                                 "holdout_baseline": base,
                                                 "train_countries": sorted(set(ho["ctry"].tolist()) | set(tr["ctry"].tolist()))}, indent=1))
    imp = mdl.feature_importance("gain")
    log("gain: " + ", ".join(f"{feats[i]}={imp[i]/imp.sum():.3f}" for i in np.argsort(-imp)[:12]))

    # ---- bias / context report on the holdout: per-entity F0.5 by segment
    f_new = _entity_f05(decide(p3h, gh, len(nth), *rule3), yh, gh, nth)
    f_old = _entity_f05(decide(p2h, gh, len(nth), *rule), yh, gh, nth)
    nonlat = np.bincount(gh, weights=(Th[:, -1] > 0) & (yh == 1), minlength=len(nth)) > 0
    segs = {"all": np.ones(len(nth), bool)}
    for c in np.unique(ho["ctry"]):
        segs[f"country={c}"] = ho["ctry"] == c
    segs.update({"has non-Latin true copy": nonlat, "S1 address empty": ho["addr_empty"], "singleton (no true match)": nth == 0,
                 "1-2 true matches": (nth >= 1) & (nth <= 2), "3+ true matches": nth >= 3})
    for s, msk in segs.items():
        log(f"  {s:28s} n={int(msk.sum()):6d}  stage2 {f_old[msk].mean():.4f} -> stage3 {f_new[msk].mean():.4f}")


if __name__ == "__main__":
    main()
