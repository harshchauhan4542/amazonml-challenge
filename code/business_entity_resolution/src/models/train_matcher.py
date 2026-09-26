"""Train the pairwise matching classifier and optimize the decision threshold.

Two distinct evaluation levels matter here and must not be conflated:

1. PAIR-level metrics (AUC, PR-AUC) — standard classifier diagnostics, computed on the
   held-out validation pairs.
2. ENTITY-level F0.5 — the actual competition metric (README / guidelines PDF):
   computed per S1 entity (precision/recall over its predicted vs true match set,
   including a perfect score for a correctly-empty prediction), then macro-averaged
   over ALL S1 entities in the evaluation set — not just the ones that happen to have
   at least one blocking candidate. An S1 entity with zero candidates is included with
   an empty prediction (this is blocking's recall ceiling showing through, not
   something the classifier can fix, but it still bounds the achievable score).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.pair_features import FEATURE_NAMES  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, RANDOM_SEED, TRAIN_DIR  # noqa: E402


def load_pairs(pairs_dir: Path) -> pl.DataFrame:
    files = sorted(pairs_dir.glob("part_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no part_*.parquet files in {pairs_dir}")
    print(f"[train] loading {len(files)} parquet parts from {pairs_dir}", flush=True)
    return pl.concat([pl.read_parquet(f) for f in files])


def entity_level_f_beta(
    predicted: dict[str, set[str]], truth: dict[str, set[str]], all_entities: list[str], beta: float = 0.5
) -> tuple[float, dict]:
    """Macro-averaged F_beta over every entity in `all_entities` (README formula)."""
    scores = []
    n_singleton_correct = 0
    n_singleton_total = 0
    n_false_positive_on_singleton = 0
    for eid in all_entities:
        pred = predicted.get(eid, set())
        true = truth.get(eid, set())
        if not true:
            n_singleton_total += 1
            if not pred:
                scores.append(1.0)
                n_singleton_correct += 1
            else:
                scores.append(0.0)
                n_false_positive_on_singleton += 1
            continue
        if not pred:
            scores.append(0.0)
            continue
        tp = len(pred & true)
        precision = tp / len(pred)
        recall = tp / len(true)
        if precision == 0 and recall == 0:
            f = 0.0
        else:
            f = (1 + beta**2) * precision * recall / (beta**2 * precision + recall) if (precision + recall) > 0 else 0.0
        scores.append(f)
    macro_f = float(np.mean(scores))
    details = {
        "n_entities": len(all_entities),
        "n_singletons": n_singleton_total,
        "singleton_accuracy_pct": round(100 * n_singleton_correct / n_singleton_total, 2) if n_singleton_total else None,
        "false_positive_on_singleton": n_false_positive_on_singleton,
    }
    return macro_f, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-dir", type=Path, default=ARTIFACTS_DIR / "training_data" / "pairs")
    parser.add_argument("--model-out", type=Path, default=ARTIFACTS_DIR / "models" / "matcher.txt")
    parser.add_argument("--num-boost-round", type=int, default=400)
    args = parser.parse_args()

    df = load_pairs(args.pairs_dir)
    print(f"[train] total pairs: {len(df)}, positive: {df['label'].sum()}", flush=True)

    train_df = df.filter(pl.col("split") == "train_pool")
    val_df = df.filter(pl.col("split") == "val")
    print(f"[train] train_pool pairs: {len(train_df)}, val pairs: {len(val_df)}", flush=True)

    X_train = train_df.select(FEATURE_NAMES).to_numpy()
    y_train = train_df["label"].to_numpy()
    X_val = val_df.select(FEATURE_NAMES).to_numpy()
    y_val = val_df["label"].to_numpy()

    n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
    scale_pos_weight = n_neg / max(1, n_pos)
    print(f"[train] scale_pos_weight = {scale_pos_weight:.2f} ({n_pos} pos / {n_neg} neg)", flush=True)

    train_set = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_NAMES)
    val_set = lgb.Dataset(X_val, label=y_val, feature_name=FEATURE_NAMES, reference=train_set)

    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "num_leaves": 63,
        "learning_rate": 0.05,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "scale_pos_weight": scale_pos_weight,
        "seed": RANDOM_SEED,
        "verbose": -1,
    }

    t0 = time.time()
    model = lgb.train(
        params, train_set, num_boost_round=args.num_boost_round, valid_sets=[val_set],
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
    )
    print(f"[train] training took {time.time()-t0:.1f}s, best iteration = {model.best_iteration}", flush=True)

    importances = sorted(zip(FEATURE_NAMES, model.feature_importance(importance_type="gain")), key=lambda t: -t[1])
    print("[train] top 15 features by gain:", flush=True)
    for name, imp in importances[:15]:
        print(f"    {name}: {imp:.1f}", flush=True)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.model_out))
    print(f"[train] saved model to {args.model_out}", flush=True)

    val_probs = model.predict(X_val, num_iteration=model.best_iteration)

    # --- Entity-level F0.5 threshold sweep ---
    val_ids = set(np.loadtxt(ARTIFACTS_DIR / "splits" / "val_entity_ids.txt", dtype=str).tolist())
    gt = pl.read_csv(TRAIN_DIR / "train_ground_truth.tsv", separator="\t", infer_schema=False).with_columns(
        pl.col("matched_entity_ids").fill_null("")
    )
    truth = {
        row["source1_entity_id"]: {m for m in row["matched_entity_ids"].split(",") if m}
        for row in gt.iter_rows(named=True)
        if row["source1_entity_id"] in val_ids
    }
    all_val_entities = list(val_ids)

    val_s1 = val_df["source1_entity_id"].to_numpy()
    val_cand = val_df["candidate_entity_id"].to_numpy()

    best_threshold, best_f = 0.5, -1.0
    sweep_results = []
    for threshold in np.arange(0.3, 0.99, 0.02):
        predicted: dict[str, set[str]] = {}
        keep = val_probs >= threshold
        for s1_id, cand_id in zip(val_s1[keep], val_cand[keep]):
            predicted.setdefault(s1_id, set()).add(cand_id)
        macro_f, _ = entity_level_f_beta(predicted, truth, all_val_entities)
        sweep_results.append((round(threshold, 2), macro_f))
        if macro_f > best_f:
            best_f, best_threshold = macro_f, threshold

    print("[train] threshold sweep (entity-level macro F0.5):", flush=True)
    for th, f in sweep_results:
        marker = " <-- best" if th == round(best_threshold, 2) else ""
        print(f"    threshold={th:.2f}: F0.5={f:.4f}{marker}", flush=True)

    predicted_best: dict[str, set[str]] = {}
    keep = val_probs >= best_threshold
    for s1_id, cand_id in zip(val_s1[keep], val_cand[keep]):
        predicted_best.setdefault(s1_id, set()).add(cand_id)
    final_f, details = entity_level_f_beta(predicted_best, truth, all_val_entities)
    print(f"[train] BEST threshold = {best_threshold:.2f}, entity-level macro F0.5 = {final_f:.4f}", flush=True)
    print(f"[train] details: {details}", flush=True)

    with open(args.model_out.with_suffix(".threshold.txt"), "w") as f:
        f.write(str(best_threshold))
    print(f"[train] saved threshold to {args.model_out.with_suffix('.threshold.txt')}", flush=True)


if __name__ == "__main__":
    main()
