#!/usr/bin/env python3
"""Train BGI end-to-end.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py data.max_rows=50000 train.epochs=5

The script:
    1. Loads transactions from data/raw/ (auto-detects schema).
    2. Chronological train/val/test split.
    3. Fits the tabular feature pipeline and tabular model (XGBoost).
    4. Fits the graph arm.
    5. Fits the stacking ensemble on the validation set.
    6. Evaluates on held-out test set.
    7. Saves the complete bundle to artifacts/.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# Allow "python scripts/train.py" from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bgi.config import load_config                              # noqa: E402
from bgi.data import load_transactions, time_aware_split        # noqa: E402
from bgi.features import TabularFeaturePipeline                 # noqa: E402
from bgi.inference import HybridScorer                          # noqa: E402
from bgi.models import GraphArm, StackingEnsemble, TabularArm   # noqa: E402


log = logging.getLogger("bgi.train")


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute the metrics fraud systems are actually judged on."""
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
    )

    out = {
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "auc_pr": float(average_precision_score(y_true, y_score)),
    }
    # Recall at fixed FPR budgets — the metric banks actually care about.
    # Lower FPR budget = fewer false blocks on legit customers.
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    for budget in [0.001, 0.005, 0.01, 0.05]:
        mask = fpr <= budget
        if mask.any():
            out[f"recall_at_{budget:g}_fpr"] = float(tpr[mask].max())
        else:
            out[f"recall_at_{budget:g}_fpr"] = 0.0
    return out


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*", help="key.path=value overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    log.info("Config loaded from %s", args.config)

    # ------------------------------------------------------------ 1. Load data
    raw_path = Path(cfg["data"]["raw_path"])
    if not raw_path.exists():
        log.error(
            "Raw data file missing: %s\n"
            "Generate synthetic data with: python scripts/generate_synthetic_data.py",
            raw_path,
        )
        return 1

    df, schema = load_transactions(raw_path, max_rows=cfg["data"]["max_rows"])
    log.info("Loaded %d rows. Fraud rate: %.4f", len(df), df["label"].mean())

    # ------------------------------------------------------------ 2. Split
    train_df, val_df, test_df = time_aware_split(
        df,
        val_fraction=cfg["data"]["val_fraction"],
        test_fraction=cfg["data"]["test_fraction"],
    )
    log.info(
        "Split: train=%d val=%d test=%d. "
        "Fraud rates: train=%.4f val=%.4f test=%.4f",
        len(train_df), len(val_df), len(test_df),
        train_df["label"].mean(), val_df["label"].mean(), test_df["label"].mean(),
    )

    # ------------------------------------------------------------ 3. Tabular arm
    log.info("Fitting tabular feature pipeline...")
    tab_pipe = TabularFeaturePipeline().fit(train_df)

    # Walk train chronologically to build rolling features.
    tab_pipe.reset_state()
    X_train_tab = tab_pipe.transform(train_df)

    # For val/test, we want the pipeline to reflect history from train+... but
    # to keep things leakage-safe we reset and walk each split from the prior.
    # Simpler: keep the state from train, continue into val, then into test.
    X_val_tab = tab_pipe.transform(val_df)
    X_test_tab = tab_pipe.transform(test_df)

    log.info("Tabular feature shape: train=%s val=%s test=%s",
             X_train_tab.shape, X_val_tab.shape, X_test_tab.shape)

    log.info("Training tabular arm (%s)...", "xgboost" if _has_xgb() else "sklearn-fallback")
    tabular_arm = TabularArm(config=cfg["models"]["xgboost"])
    tabular_arm.fit(
        X_train_tab, train_df["label"].values.astype(np.int32),
        X_val_tab, val_df["label"].values.astype(np.int32),
    )

    tab_train_scores = tabular_arm.predict_proba(X_train_tab)
    tab_val_scores = tabular_arm.predict_proba(X_val_tab)
    tab_test_scores = tabular_arm.predict_proba(X_test_tab)

    # ------------------------------------------------------------ 4. Graph arm
    log.info("Training graph arm (%s)...", "dgl" if _has_dgl() else "sklearn-fallback")
    graph_arm = GraphArm(config=cfg["models"]["graph"])
    graph_arm.fit(
        train_df, train_df["label"].values.astype(np.int32),
        val_df, val_df["label"].values.astype(np.int32),
    )
    graph_train_scores = graph_arm.predict_proba(train_df)
    graph_val_scores = graph_arm.predict_proba(val_df)
    graph_test_scores = graph_arm.predict_proba(test_df)

    # ------------------------------------------------------------ 5. Ensemble
    # We fit the stacker on VALIDATION only (prevents overfitting to train scores,
    # which XGBoost overfits on its own training set).
    log.info("Training stacking ensemble on validation scores...")
    ensemble = StackingEnsemble(C=cfg["models"]["ensemble"]["C"])
    ensemble.fit(
        tab_val_scores, graph_val_scores,
        val_df["label"].values.astype(np.int32),
    )
    ensemble_test_scores = ensemble.predict_proba(tab_test_scores, graph_test_scores)

    # ------------------------------------------------------------ 6. Metrics
    y_test = test_df["label"].values.astype(np.int32)
    metrics = {
        "tabular_only": compute_metrics(y_test, tab_test_scores),
        "graph_only":   compute_metrics(y_test, graph_test_scores),
        "ensemble":     compute_metrics(y_test, ensemble_test_scores),
        "data": {
            "train_rows": int(len(train_df)),
            "val_rows":   int(len(val_df)),
            "test_rows":  int(len(test_df)),
            "train_fraud_rate": float(train_df["label"].mean()),
            "test_fraud_rate":  float(test_df["label"].mean()),
        },
        "backends": {
            "tabular": tabular_arm.backend,
            "graph":   graph_arm.backend,
        },
    }

    print("\n" + "=" * 70)
    print("  BGI — Head-to-head results on held-out test set")
    print("=" * 70)
    print(f"{'Model':<20}{'AUC-ROC':>12}{'AUC-PR':>12}{'R@1%FPR':>12}{'R@5%FPR':>12}")
    print("-" * 70)
    for name in ["tabular_only", "graph_only", "ensemble"]:
        m = metrics[name]
        print(
            f"{name:<20}{m['auc_roc']:>12.4f}{m['auc_pr']:>12.4f}"
            f"{m['recall_at_0.01_fpr']:>12.4f}{m['recall_at_0.05_fpr']:>12.4f}"
        )
    print("=" * 70 + "\n")

    # ------------------------------------------------------------ 7. Save
    scorer = HybridScorer(
        tabular_arm=tabular_arm,
        graph_arm=graph_arm,
        ensemble=ensemble,
        tabular_pipe=tab_pipe,
        review_threshold=cfg["evaluation"].get("demo_threshold", 0.3),
        block_threshold=0.7,
    )
    # Rewarm the feature pipeline on the full dataset so serving starts with
    # accurate state.
    tab_pipe.reset_state()
    _ = tab_pipe.transform(df)

    artifacts_dir = Path("artifacts")
    scorer.save_bundle(artifacts_dir)

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    log.info("Wrote metrics to %s", metrics_path)

    return 0


def _has_xgb() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except ImportError:
        return False


def _has_dgl() -> bool:
    try:
        import dgl  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
