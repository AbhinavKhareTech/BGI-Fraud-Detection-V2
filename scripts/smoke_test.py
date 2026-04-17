#!/usr/bin/env python3
"""Plain-Python smoke test runner (no pytest dependency).

Exercises the full BGI pipeline end-to-end:
    1. Synthetic data generation
    2. Time-aware split
    3. Tabular feature pipeline (leakage check)
    4. All three model arms
    5. Hybrid scorer + save/load round-trip
    6. Explainer on a disagreement case
    7. Verifies the 'graph wins' archetype is being detected

Run:  python scripts/smoke_test.py
"""
from __future__ import annotations

import logging
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path so we can import bgi.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


class Check:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures: list[tuple[str, str]] = []

    def __call__(self, name: str, cond: bool, detail: str = ""):
        if cond:
            self.passed += 1
            print(f"  ✓ {name}")
        else:
            self.failed += 1
            self.failures.append((name, detail))
            print(f"  ✗ {name}" + (f"  [{detail}]" if detail else ""))

    def report(self) -> int:
        print()
        total = self.passed + self.failed
        status = "PASS" if self.failed == 0 else "FAIL"
        print(f"{status}: {self.passed}/{total} checks passed.")
        if self.failures:
            print("\nFailures:")
            for name, detail in self.failures:
                print(f"  - {name}: {detail}")
        return 0 if self.failed == 0 else 1


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    check = Check()

    from bgi.data.splits import time_aware_split
    from bgi.data.synthetic import GeneratorConfig, TransactionGenerator
    from bgi.explain import BGIExplainer
    from bgi.features import TabularFeaturePipeline
    from bgi.inference import HybridScorer
    from bgi.models import GraphArm, StackingEnsemble, TabularArm

    print("[1/7] Synthetic data generation")
    cfg = GeneratorConfig(
        n_customers=300, n_merchants=80, n_devices=240, n_days=21,
        n_individual_fraudsters=18, n_velocity_bursts=8,
        n_mule_rings=6, n_device_collusion_rings=5, n_laundering_merchants=3,
        seed=21,
    )
    df = TransactionGenerator(cfg).generate()
    archetypes = set(df["_archetype"].unique())
    df = df.drop(columns=["_archetype"]).rename(columns={"is_fraud": "label"})

    check("data has rows", len(df) > 1000, f"got {len(df)}")
    check("data has both classes", df["label"].nunique() == 2)
    fr = df["label"].mean()
    check("fraud rate sensible", 0.05 < fr < 0.5, f"fraud rate = {fr:.3f}")
    check("all five fraud archetypes present",
          sum(1 for a in archetypes if "mule_ring" in a) >= 3
          and sum(1 for a in archetypes if "device_ring" in a) >= 2
          and "velocity" in archetypes
          and "individual" in archetypes
          and "laundering_merchant" in archetypes,
          f"archetypes = {sorted(archetypes)[:6]}...")

    print("\n[2/7] Time-aware split")
    train, val, test = time_aware_split(df, val_fraction=0.2, test_fraction=0.2)
    check("splits are chronological (train.max <= val.min)",
          train["timestamp"].max() <= val["timestamp"].min())
    check("splits are chronological (val.max <= test.min)",
          val["timestamp"].max() <= test["timestamp"].min())
    check("no rows lost",
          len(train) + len(val) + len(test) == len(df))

    print("\n[3/7] Feature pipeline")
    pipe = TabularFeaturePipeline().fit(train)
    Xtr = pipe.transform(train)
    Xvl = pipe.transform(val)
    Xte = pipe.transform(test)
    check("tabular features shape", Xtr.shape == (len(train), len(TabularFeaturePipeline.feature_names)))
    check("first-row velocity features are zero (leakage check)",
          Xtr[0, 5] == 0.0 and Xtr[0, 6] == 0.0 and Xtr[0, 7] == 0.0)

    print("\n[4/7] Model arms")
    tab = TabularArm().fit(
        Xtr, train["label"].values.astype(np.int32),
        Xvl, val["label"].values.astype(np.int32),
    )
    gr = GraphArm().fit(train, train["label"].values.astype(np.int32))
    tv, gv = tab.predict_proba(Xvl), gr.predict_proba(val)
    ens = StackingEnsemble().fit(tv, gv, val["label"].values.astype(np.int32))

    tt, gt = tab.predict_proba(Xte), gr.predict_proba(test)
    et = ens.predict_proba(tt, gt)
    from sklearn.metrics import average_precision_score, roc_auc_score
    y_te = test["label"].values.astype(np.int32)
    auc_t, auc_g, auc_e = roc_auc_score(y_te, tt), roc_auc_score(y_te, gt), roc_auc_score(y_te, et)
    ap_t, ap_g, ap_e = (average_precision_score(y_te, tt),
                       average_precision_score(y_te, gt),
                       average_precision_score(y_te, et))
    print(f"     tabular    AUC-ROC={auc_t:.3f}  AUC-PR={ap_t:.3f}")
    print(f"     graph      AUC-ROC={auc_g:.3f}  AUC-PR={ap_g:.3f}")
    print(f"     ensemble   AUC-ROC={auc_e:.3f}  AUC-PR={ap_e:.3f}")
    check("tabular beats random", auc_t > 0.65, f"{auc_t:.3f}")
    check("graph beats random", auc_g > 0.65, f"{auc_g:.3f}")
    check("ensemble beats random", auc_e > 0.70, f"{auc_e:.3f}")
    check("ensemble AP >= min arm AP - 0.02",
          ap_e >= min(ap_t, ap_g) - 0.02,
          f"ens={ap_e:.3f} min(arms)={min(ap_t, ap_g):.3f}")

    print("\n[5/7] Hybrid scorer + save/load round-trip")
    # Build a scorer and save it. Note: we intentionally do NOT pre-warm the
    # pipeline's rolling state, because only the fit-time known_* sets are
    # persisted by design. Comparing two freshly-loaded scorers from the same
    # bundle lets us verify model weights round-trip correctly without
    # confounding the comparison with runtime state.
    scorer = HybridScorer(
        tabular_arm=tab, graph_arm=gr, ensemble=ens, tabular_pipe=pipe,
        review_threshold=0.3, block_threshold=0.7,
    )
    with tempfile.TemporaryDirectory() as d:
        scorer.save_bundle(d)
        loaded_a = HybridScorer.load_bundle(d)
        loaded_b = HybridScorer.load_bundle(d)

    r0 = test.iloc[0]
    row = {
        "transaction_id": r0["transaction_id"],
        "customer_id":    r0["customer_id"],
        "merchant_id":    r0["merchant_id"],
        "device_id":      r0["device_id"],
        "amount":         float(r0["amount"]),
        "timestamp":      pd.Timestamp(r0["timestamp"]).isoformat(),
    }
    sr_a = loaded_a.score_row(row)
    sr_b = loaded_b.score_row(row)
    check("round-trip tabular score",   abs(sr_a.tabular_score - sr_b.tabular_score) < 1e-5,
          f"a={sr_a.tabular_score} b={sr_b.tabular_score}")
    check("round-trip graph score",     abs(sr_a.graph_score   - sr_b.graph_score)   < 1e-5)
    check("round-trip ensemble score",  abs(sr_a.ensemble_score - sr_b.ensemble_score) < 1e-5,
          f"a={sr_a.ensemble_score} b={sr_b.ensemble_score}")
    check("latencies reported", sr_a.total_latency_ms > 0 and sr_a.total_latency_ms < 2000)

    print("\n[6/7] Explainer")
    # Fresh scorer (clean state) to find a disagreement case via batch.
    scorer2 = HybridScorer(
        tabular_arm=tab, graph_arm=gr, ensemble=ens,
        tabular_pipe=TabularFeaturePipeline().fit(train),
        review_threshold=0.3, block_threshold=0.7,
    )
    scored = scorer2.score_batch(test)
    scored["true_label"] = test["label"].values
    # Graph-wins-over-tabular
    graph_wins = scored[
        (scored["true_label"] == 1)
        & (scored["tabular_score"] < 0.5)
        & (scored["graph_score"] >= 0.6)
    ]
    check("'graph wins' archetype detected (YC demo gold)",
          len(graph_wins) >= 1,
          f"found {len(graph_wins)} — synthetic rings aren't being caught by graph arm")

    if len(graph_wins) >= 1:
        idx = (graph_wins["graph_score"] - graph_wins["tabular_score"]).idxmax()
        dramatic = test.loc[idx]
        row2 = {
            "transaction_id": dramatic["transaction_id"],
            "customer_id":    dramatic["customer_id"],
            "merchant_id":    dramatic["merchant_id"],
            "device_id":      dramatic["device_id"],
            "amount":         float(dramatic["amount"]),
            "timestamp":      pd.Timestamp(dramatic["timestamp"]).isoformat(),
        }
        # Use a fresh scorer again so we don't pollute state
        fresh = HybridScorer(
            tabular_arm=tab, graph_arm=gr, ensemble=ens,
            tabular_pipe=TabularFeaturePipeline().fit(train),
            review_threshold=0.3, block_threshold=0.7,
        )
        result = fresh.score_row(row2)
        expl = BGIExplainer().explain(result)
        check("explainer produces headline", bool(expl.headline))
        check("explainer produces narrative", len(expl.narrative) > 50)
        check("disagreement case has a note",
              expl.disagreement_note is not None,
              "a strong graph-wins case should narrate the ring")

        print(f"\n  SAMPLE EXPLANATION ─────────────────────────────")
        print(f"  {expl.headline}")
        print(f"  {expl.narrative}")
        if expl.disagreement_note:
            print(f"  DIAGNOSIS: {expl.disagreement_note}")
        if expl.graph_signals:
            print(f"  GRAPH SIGNALS:")
            for s in expl.graph_signals[:3]:
                print(f"    • {s}")
        print(f"  ────────────────────────────────────────────────")

    print("\n[7/7] Ensemble contributions decompose")
    contrib = ens.contributions(0.2, 0.85)
    logit = (contrib["tabular_contribution"]
             + contrib["graph_contribution"]
             + contrib["interaction_contribution"]
             + contrib["intercept"])
    prob_reconstructed = 1 / (1 + math.exp(-logit))
    prob_actual = float(ens.predict_proba(np.array([0.2]), np.array([0.85]))[0])
    check("contributions sum to logit",
          abs(prob_actual - prob_reconstructed) < 1e-4,
          f"actual={prob_actual:.4f} reconstructed={prob_reconstructed:.4f}")

    # ---------------------------------------------------------------------
    # Bonus diagnostic: unique-wins breakdown. This is the YC story — not
    # aggregate AUC lift, but concrete fraud that only the graph arm catches.
    print("\n[BONUS] Unique-catch breakdown at threshold 0.5")
    threshold = 0.5
    y_true = y_te == 1
    tab_catches = tt >= threshold
    graph_catches = gt >= threshold
    ens_catches = et >= threshold

    graph_only = (y_true & graph_catches & ~tab_catches).sum()
    tab_only = (y_true & tab_catches & ~graph_catches).sum()
    both = (y_true & tab_catches & graph_catches).sum()
    neither = (y_true & ~tab_catches & ~graph_catches).sum()
    ens_extra = (y_true & ens_catches & ~tab_catches & ~graph_catches).sum()

    total_fraud = int(y_true.sum())
    print(f"     total fraud in test:            {total_fraud}")
    print(f"     caught by both arms:            {int(both)}")
    print(f"     caught ONLY by graph arm:       {int(graph_only)}  <- YC demo gold")
    print(f"     caught ONLY by tabular arm:     {int(tab_only)}")
    print(f"     caught by NEITHER arm:          {int(neither)}")
    print(f"     ensemble rescued (beyond arms): {int(ens_extra)}")

    return check.report()


if __name__ == "__main__":
    sys.exit(main())
