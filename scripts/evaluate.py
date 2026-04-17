#!/usr/bin/env python3
"""Evaluate a trained BGI bundle and surface the YC-demo gold.

The magic of the YC demo is showing concrete transactions where:
    - XGBoost alone would have approved (low tabular score)
    - The graph arm saw a ring signal (high graph score)
    - The ensemble correctly blocked the transaction

This script finds those cases, prints them, and writes them to
`artifacts/disagreement_cases.json` for the demo UI to load.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --top-k 20
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bgi.config import load_config                       # noqa: E402
from bgi.data import load_transactions, time_aware_split # noqa: E402
from bgi.explain import BGIExplainer                     # noqa: E402
from bgi.inference import HybridScorer                   # noqa: E402


log = logging.getLogger("bgi.eval")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="How many disagreement cases to surface.",
    )
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    artifacts_dir = Path(args.artifacts)

    # ------------------------------------------------------------ load
    log.info("Loading bundle from %s ...", artifacts_dir)
    scorer = HybridScorer.load_bundle(artifacts_dir)
    explainer = BGIExplainer()

    raw_path = Path(cfg["data"]["raw_path"])
    df, _ = load_transactions(raw_path, max_rows=cfg["data"]["max_rows"])
    _, _, test_df = time_aware_split(
        df,
        val_fraction=cfg["data"]["val_fraction"],
        test_fraction=cfg["data"]["test_fraction"],
    )

    # ------------------------------------------------------------ score
    log.info("Scoring %d test transactions in batch...", len(test_df))
    scored = scorer.score_batch(test_df)
    scored["true_label"] = test_df["label"].values

    # ------------------------------------------------------------ find gold
    # "Graph caught what tabular missed" = true frauds where tabular < 0.5
    # but graph >= 0.7. This is the textbook ring-detection win.
    gold_mask = (
        (scored["true_label"] == 1)
        & (scored["tabular_score"] < 0.5)
        & (scored["graph_score"] >= 0.7)
    )
    gold = scored[gold_mask].copy()
    gold["gap"] = gold["graph_score"] - gold["tabular_score"]
    gold = gold.sort_values("gap", ascending=False).head(args.top_k)

    # And the opposite: individual velocity attacks where XGBoost saw it
    # but graph didn't.
    tab_win_mask = (
        (scored["true_label"] == 1)
        & (scored["graph_score"] < 0.5)
        & (scored["tabular_score"] >= 0.7)
    )
    tab_wins = scored[tab_win_mask].copy()
    tab_wins["gap"] = tab_wins["tabular_score"] - tab_wins["graph_score"]
    tab_wins = tab_wins.sort_values("gap", ascending=False).head(args.top_k)

    # ------------------------------------------------------------ report
    print("\n" + "=" * 70)
    print("  YC DEMO GOLD — transactions where the graph arm caught a")
    print("                  ring that XGBoost would have let through")
    print("=" * 70)
    if len(gold) == 0:
        print("  (none found — check that synthetic rings are being generated)")
    for _, row in gold.iterrows():
        print(
            f"  tx={row['transaction_id']:<14} "
            f"cust={row['customer_id']:<10} "
            f"merch={row['merchant_id']:<8} "
            f"amt=${row['amount']:>7.2f}  "
            f"|  xgb={row['tabular_score']:.2f}  "
            f"graph={row['graph_score']:.2f}  "
            f"ens={row['ensemble_score']:.2f}"
        )
    print()

    print("=" * 70)
    print("  COMPLEMENT — transactions where XGBoost caught a solo attacker")
    print("               that the graph arm saw as a normal neighborhood")
    print("=" * 70)
    if len(tab_wins) == 0:
        print("  (none found)")
    for _, row in tab_wins.iterrows():
        print(
            f"  tx={row['transaction_id']:<14} "
            f"cust={row['customer_id']:<10} "
            f"merch={row['merchant_id']:<8} "
            f"amt=${row['amount']:>7.2f}  "
            f"|  xgb={row['tabular_score']:.2f}  "
            f"graph={row['graph_score']:.2f}  "
            f"ens={row['ensemble_score']:.2f}"
        )
    print()

    # ------------------------------------------------------------ persist
    # Write disagreement cases for the demo UI. We rescore them one-by-one
    # through the live path so the UI shows real per-stage latencies.
    log.info("Generating detailed explanations for the demo UI...")
    # Reload scorer to reset streaming state.
    scorer = HybridScorer.load_bundle(artifacts_dir)

    demo_cases: list[dict] = []
    # A mix: 5 graph-wins, 3 tabular-wins, 2 legits, 2 shared-catches.
    graph_wins = gold.head(5)
    tabular_wins_pick = tab_wins.head(3)

    legit_pick = (
        scored[(scored["true_label"] == 0) & (scored["ensemble_score"] < 0.1)]
        .head(2)
    )
    shared_catches = (
        scored[
            (scored["true_label"] == 1)
            & (scored["tabular_score"] >= 0.6)
            & (scored["graph_score"] >= 0.6)
        ]
        .head(2)
    )

    # Order matters for the demo narrative: start with a clean case, then the
    # "aha" graph-wins, then the tabular-wins, then shared catches.
    ordered = list(legit_pick.index) + list(graph_wins.index) + \
              list(tabular_wins_pick.index) + list(shared_catches.index)

    # Score each through the live (single-row) path so latencies are real.
    for idx in ordered:
        row_series = test_df.loc[idx]
        # Convert to a plain dict. Handle Timestamp.
        row = {
            "transaction_id": str(row_series["transaction_id"]),
            "customer_id": str(row_series["customer_id"]),
            "merchant_id": str(row_series["merchant_id"]),
            "device_id": str(row_series["device_id"]) if "device_id" in row_series and row_series["device_id"] is not None else "",
            "amount": float(row_series["amount"]),
            "timestamp": row_series["timestamp"].isoformat(),
        }
        result = scorer.score_row(row)
        explanation = explainer.explain(result)

        demo_cases.append({
            "transaction": row,
            "true_label": int(row_series["label"]),
            "result": result.to_dict(),
            "explanation": explanation.to_dict(),
        })

    out_path = artifacts_dir / "disagreement_cases.json"
    out_path.write_text(json.dumps(demo_cases, indent=2, default=str))
    log.info("Wrote %d demo cases to %s", len(demo_cases), out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
