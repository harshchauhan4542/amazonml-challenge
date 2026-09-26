"""Final v2 matcher: two-stage LightGBM with entity-grouped 5-fold CV.

Stage 1: pair features (48 similarity + 25 difference) -> p1 (out-of-fold for train).
Stage 2: stage-1 features + per-group aggregates of p1 + context features (similarity to
         the group's top-3 candidates by p1) -> p2. Variants: base LightGBM, extra-trees
         LightGBM, and their isotonic-calibrated average; best by CV is kept.
Decision: p2 >= t and p2 >= alpha * max(group), (t, alpha) tuned on OOF p2 for macro F0.5.

Reports: 5-fold CV macro F0.5 (train entities) and the untouched holdout score.

    python -m src.v2.train2
"""

from __future__ import annotations

import json
import os
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.utils.config import ARTIFACTS_DIR  # noqa: E402
from src.v2.candgen import CountryIndex  # noqa: E402
from src.v2.context import CONTEXT_FEATURES, context_features  # noqa: E402
from src.v2.diff_features import DIFF_FEATURES  # noqa: E402
from src.v2.stack import GROUP_FEATURES, decide, group_features, macro_f05_pred, tune  # noqa: E402

PAIRS = ARTIFACTS_DIR / "v2_pairs"
MODELS = ARTIFACTS_DIR / "v2_models"
CACHE = ARTIFACTS_DIR / "v2_cache" / "train"
BASE = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=14, seed=7)
EXTRA = dict(BASE, extra_trees=True, num_leaves=127, feature_fraction=0.7, seed=23)


def cv(X, y, g, params, folds=5, rounds=3000):
    oof = np.zeros(len(y))
    its = []
    for tr, va in GroupKFold(folds).split(X, y, g):
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), rounds, valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        its.append(m.best_iteration)
    return oof, int(np.mean(its) * 1.1)


def ctx(d, p1, ixs):
    out = np.zeros((len(p1), len(CONTEXT_FEATURES)), np.float32)
    ptr, ec = d["pq_ptr"], d["ent_country"]
    for c, ix in ixs.items():
        gi = np.nonzero(ec == c)[0]
        if not len(gi):
            continue
        g0, g1 = gi.min(), gi.max() + 1
        a, b = ptr[g0], ptr[g1]
        out[a:b] = context_features(ix, ptr[g0 : g1 + 1] - a, d["rows"][a:b], p1[a:b])
    return out


def main() -> None:
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)  # noqa: E731
    dt, dv = dict(np.load(PAIRS / "train.npz")), dict(np.load(PAIRS / "val.npz"))
    base_names = json.loads((PAIRS / "meta.json").read_text())["features"]
    X1, X1v = np.hstack([dt["X"], dt["D"]]), np.hstack([dv["X"], dv["D"]])
    y, g, nt = dt["y"], dt["group"], dt["ntrue"]
    yv, gv, ntv = dv["y"], dv["group"], dv["ntrue"]
    ixs = {c: CountryIndex(CACHE / c) for c in np.unique(dt["ent_country"])}
    log(f"train {X1.shape}, val {X1v.shape}")

    oof1, it1 = cv(X1, y, g, BASE)
    f1 = tune(oof1, y, g, nt, lows=(1.0,))
    log(f"stage 1: 5-fold CV macro F0.5 {f1[0]:.4f} {f1[1]}, rounds {it1}")
    m1 = lgb.train(BASE, lgb.Dataset(X1, y), it1)
    p1v = m1.predict(X1v)

    X2 = np.hstack([X1, group_features(oof1, g, len(nt)), ctx(dt, oof1, ixs)])
    X2v = np.hstack([X1v, group_features(p1v, gv, len(ntv)), ctx(dv, p1v, ixs)])
    log("stage-2 features built")
    res = {}
    for name, params in (("lgb", BASE), ("lgb_extra", EXTRA)):
        oof2, it2 = cv(X2, y, g, params)
        res[name] = (oof2, it2)
        f = tune(oof2, y, g, nt, lows=(1.0,))
        log(f"stage 2 {name}: 5-fold CV macro F0.5 {f[0]:.4f} {f[1]}, rounds {it2}")
    cal = {k: IsotonicRegression(out_of_bounds="clip").fit(v[0], y) for k, v in res.items()}
    ens = np.mean([cal[k].predict(v[0]) for k, v in res.items()], axis=0)
    fe = tune(ens, y, g, nt, lows=(1.0,))
    log(f"stage 2 ensemble (isotonic avg): 5-fold CV macro F0.5 {fe[0]:.4f} {fe[1]}")

    scores = {k: tune(v[0], y, g, nt, lows=(1.0,)) for k, v in res.items()}
    best = max(scores, key=lambda k: scores[k][0])
    use_ens = bool(fe[0] > scores[best][0] + 0.0005)
    members = list(res) if use_ens else [best]
    cv_f, rule = (fe if use_ens else scores[best])
    log(f"chosen: {'ensemble ' + '+'.join(members) if use_ens else best}; CV macro F0.5 {cv_f:.4f}; rule {rule}")

    MODELS.mkdir(parents=True, exist_ok=True)
    m1.save_model(str(MODELS / "stage1.txt"))
    pv = []
    for k in members:
        m2 = lgb.train(BASE if k == "lgb" else EXTRA, lgb.Dataset(X2, y), res[k][1])
        m2.save_model(str(MODELS / f"stage2_{k}.txt"))
        p = m2.predict(X2v)
        if use_ens:
            np.savez(MODELS / f"stage2_{k}.iso.npz", x=cal[k].X_thresholds_, y=cal[k].y_thresholds_)
            p = cal[k].predict(p)
        pv.append(p)
    p2v = np.mean(pv, axis=0)
    t, alpha, tl = rule
    hold = macro_f05_pred(decide(p2v, gv, len(ntv), t, alpha, tl), yv, gv, ntv)
    ceil = macro_f05_pred(yv == 1, yv, gv, ntv)
    log(f"HOLDOUT (20,000 untouched val entities): macro F0.5 {hold:.4f}  (blocking ceiling {ceil:.4f})")
    feats = base_names + DIFF_FEATURES
    (MODELS / "final.json").write_text(json.dumps({
        "stage1_features": feats, "stage2_extra": GROUP_FEATURES + CONTEXT_FEATURES, "members": members,
        "ensemble": use_ens, "rule": list(rule), "cv_f05": cv_f, "holdout_f05": hold, "holdout_ceiling": ceil,
        "stage1_cv_f05": f1[0], "stage2_cv": {k: v[0] for k, v in scores.items()}, "ensemble_cv": fe[0],
    }, indent=1))
    np.save(MODELS / "val_p2.npy", p2v)


if __name__ == "__main__":
    main()
