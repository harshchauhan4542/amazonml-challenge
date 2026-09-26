"""v2 matcher: entity-grouped 5-fold CV, model variants, calibration, ensemble, and a
decision rule tuned directly for entity-level macro F0.5.

Decision rule per S1 entity: predict candidate c iff
    p(c) >= t   and   p(c) >= alpha * max_c' p(c')
(t, alpha) tuned on out-of-fold predictions — alpha trims weak candidates next to a
confident one, which is where precision is lost on multi-match entities.

    python -m src.v2.train                # CV all variants, fit the best, score holdout
"""

from __future__ import annotations

import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from src.utils.config import ARTIFACTS_DIR

PAIRS = ARTIFACTS_DIR / "v2_pairs"
MODELS = ARTIFACTS_DIR / "v2_models"

BASE = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12, seed=7)
VARIANTS = {
    "lgb": dict(BASE),
    "lgb_weighted": dict(BASE, scale_pos_weight=10.0),
    "lgb_deep": dict(BASE, num_leaves=255, min_data_in_leaf=20, learning_rate=0.03, feature_fraction=0.6, seed=11),
    "lgb_extra": dict(BASE, extra_trees=True, num_leaves=127, feature_fraction=0.7, seed=23),
}


def load(split):
    d = np.load(PAIRS / f"{split}.npz", allow_pickle=False)
    return d["X"], d["y"].astype(np.int8), d["group"], d["ntrue"]


def macro_f05(prob, y, group, ntrue, t, alpha):
    """Entity-level macro F0.5 (README formula); entities are 0..len(ntrue)-1, including
    those with no candidates at all."""
    G = len(ntrue)
    gmax = np.zeros(G)
    np.maximum.at(gmax, group, prob)
    pred = (prob >= t) & (prob >= alpha * gmax[group])
    npred = np.bincount(group, weights=pred, minlength=G)
    tp = np.bincount(group, weights=pred & (y == 1), minlength=G)
    f = np.zeros(G)
    single = ntrue == 0
    f[single] = (npred[single] == 0)
    m = (~single) & (tp > 0)
    p = tp[m] / npred[m]
    r = tp[m] / ntrue[m]
    f[m] = 1.25 * p * r / (0.25 * p + r)
    return f.mean()


def tune_rule(prob, y, group, ntrue):
    best = (-1, None, None)
    for t in np.concatenate([np.arange(0.05, 0.9, 0.05), np.arange(0.9, 0.995, 0.01)]):
        for alpha in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            f = macro_f05(prob, y, group, ntrue, t, alpha)
            if f > best[0]:
                best = (f, float(t), alpha)
    return best


def cv_oof(X, y, group, params, folds=5, rounds=2000):
    oof = np.zeros(len(y))
    iters = []
    for k, (tr, va) in enumerate(GroupKFold(folds).split(X, y, group)):
        dtr = lgb.Dataset(X[tr], y[tr], free_raw_data=True)
        dva = lgb.Dataset(X[va], y[va], reference=dtr)
        m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
    return oof, int(np.mean(iters))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default=",".join(VARIANTS))
    ap.add_argument("--drop", type=str, default="", help="comma-separated feature names to drop")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)  # noqa: E731
    meta = json.loads((PAIRS / "meta.json").read_text())
    names = meta["features"]
    X, y, g, nt = load("train")
    Xv, yv, gv, ntv = load("val")
    keep = [i for i, n in enumerate(names) if n not in set(filter(None, args.drop.split(",")))]
    X, Xv = X[:, keep], Xv[:, keep]
    feats = [names[i] for i in keep]
    log(f"train {X.shape} pos {y.mean():.4f} entities {len(nt)} | val {Xv.shape} entities {len(ntv)} | features {len(feats)}")
    ceil = macro_f05(y.astype(float), y, g, nt, 0.5, 0.0)
    log(f"blocking ceiling (perfect classifier) CV-train {ceil:.4f}  holdout {macro_f05(yv.astype(float), yv, gv, ntv, 0.5, 0.0):.4f}")

    report = {"features": feats, "variants": {}}
    oofs, iters = {}, {}
    for v in args.variants.split(","):
        oof, it = cv_oof(X, y, g, VARIANTS[v])
        oofs[v], iters[v] = oof, it
        f, t, a = tune_rule(oof, y, g, nt)
        err = float(np.mean((oof >= 0.5) != y))
        report["variants"][v] = {"cv_f05": f, "t": t, "alpha": a, "iters": it, "pair_err@0.5": err}
        log(f"{v:14s} 5-fold CV macro F0.5 {f:.4f} (t={t:.2f}, alpha={a}) iters {it} pair-err {err:.4f}")

    # isotonic-calibrated average of the variants (calibrators fit on OOF predictions)
    cal = {v: IsotonicRegression(out_of_bounds="clip").fit(oofs[v], y) for v in oofs}
    ens_oof = np.mean([cal[v].predict(oofs[v]) for v in oofs], axis=0)
    fe, te, ae = tune_rule(ens_oof, y, g, nt)
    log(f"{'ENSEMBLE(iso)':14s} 5-fold CV macro F0.5 {fe:.4f} (t={te:.2f}, alpha={ae})")
    report["ensemble"] = {"cv_f05": fe, "t": te, "alpha": ae, "members": list(oofs)}

    best_single = max(report["variants"], key=lambda v: report["variants"][v]["cv_f05"])
    use_ens = fe > report["variants"][best_single]["cv_f05"] + 0.0005
    members = list(oofs) if use_ens else [best_single]
    rule = (te, ae) if use_ens else (report["variants"][best_single]["t"], report["variants"][best_single]["alpha"])
    log(f"final: {'ensemble of ' + ','.join(members) if use_ens else best_single}, rule t={rule[0]:.2f} alpha={rule[1]}")

    MODELS.mkdir(parents=True, exist_ok=True)
    probs = []
    imp = np.zeros(len(feats))
    for v in members:
        m = lgb.train(VARIANTS[v], lgb.Dataset(X, y), int(iters[v] * 1.1))
        m.save_model(str(MODELS / f"{v}.txt"))
        imp += m.feature_importance("gain")
        p = m.predict(Xv)
        probs.append(cal[v].predict(p) if use_ens else p)
        if use_ens:
            np.savez(MODELS / f"{v}.iso.npz", x=cal[v].X_thresholds_, y=cal[v].y_thresholds_)
    pv = np.mean(probs, axis=0)
    hold = macro_f05(pv, yv, gv, ntv, *rule)
    hold_opt = tune_rule(pv, yv, gv, ntv)
    log(f"HOLDOUT (20k val entities, untouched): macro F0.5 {hold:.4f}  [optimistic re-tuned on holdout: {hold_opt[0]:.4f}]")
    order = np.argsort(-imp)
    log("feature gain (top 15): " + ", ".join(f"{feats[i]}={imp[i]/imp.sum():.3f}" for i in order[:15]))
    log("near-zero gain: " + ", ".join(feats[i] for i in order if imp[i] / imp.sum() < 0.001))
    report.update({"final_members": members, "rule": rule, "holdout_f05": hold, "holdout_retuned": hold_opt[0],
                   "gain": {feats[i]: float(imp[i] / imp.sum()) for i in order}})
    (MODELS / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
