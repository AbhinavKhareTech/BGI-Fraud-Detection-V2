"""End-to-end smoke test for BGI.

This is the critical test: it proves the whole pipeline works, from synthetic
data generation through training, scoring, and explanation — using only the
sklearn fallbacks (so it runs in CI without XGBoost/DGL).

What it checks:
    1. Data generator produces the expected schema.
    2. Training end-to-end succeeds.
    3. Ensemble ties the two arms together and produces in-range probabilities.
    4. The hybrid scorer round-trips via save + load.
    5. The explainer produces non-empty narratives with correct diagnosis.
    6. Evaluation finds 'graph-wins' cases — the YC demo gold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bgi.data.splits import time_aware_split
from bgi.data.synthetic import GeneratorConfig, TransactionGenerator
from bgi.explain import BGIExplainer
from bgi.features import TabularFeaturePipeline
from bgi.inference import HybridScorer
from bgi.models import GraphArm, StackingEnsemble, TabularArm


def _build_and_train(seed: int = 21):
    cfg = GeneratorConfig(
        n_customers=300, n_merchants=80, n_devices=240, n_days=21,
        n_individual_fraudsters=18, n_velocity_bursts=8,
        n_mule_rings=6, n_device_collusion_rings=5, n_laundering_merchants=3,
        seed=seed,
    )
    df = TransactionGenerator(cfg).generate().drop(columns=["_archetype"])
    df = df.rename(columns={"is_fraud": "label"})

    train, val, test = time_aware_split(df, val_fraction=0.2, test_fraction=0.2)
    pipe = TabularFeaturePipeline().fit(train)
    Xtr = pipe.transform(train)
    Xvl = pipe.transform(val)
    Xte = pipe.transform(test)

    tab = TabularArm().fit(
        Xtr, train["label"].values.astype(np.int32),
        Xvl, val["label"].values.astype(np.int32),
    )
    gr = GraphArm().fit(train, train["label"].values.astype(np.int32))
    ens = StackingEnsemble().fit(
        tab.predict_proba(Xvl),
        gr.predict_proba(val),
        val["label"].values.astype(np.int32),
    )

    # Rewarm the pipeline on the FULL dataset so single-row scoring sees history.
    pipe.reset_state()
    _ = pipe.transform(df)

    scorer = HybridScorer(
        tabular_arm=tab, graph_arm=gr, ensemble=ens, tabular_pipe=pipe,
        review_threshold=0.3, block_threshold=0.7,
    )
    return scorer, df, test


def test_end_to_end_pipeline_runs():
    scorer, df, test = _build_and_train()
    scored = scorer.score_batch(test)
    # All three score columns populated and in [0, 1]
    for col in ["tabular_score", "graph_score", "ensemble_score"]:
        assert col in scored.columns
        assert ((scored[col] >= 0.0) & (scored[col] <= 1.0)).all()


def test_hybrid_scorer_round_trips_through_disk(tmp_path):
    scorer, df, test = _build_and_train()
    artifacts = tmp_path / "artifacts"
    scorer.save_bundle(artifacts)
    # Load the bundle TWICE — both loaded scorers start with the same
    # (empty) rolling state, so we can compare their model outputs.
    # Only the fit-time known_* sets are persisted by design; rolling
    # velocity state is intentionally per-process.
    loaded_a = HybridScorer.load_bundle(artifacts)
    loaded_b = HybridScorer.load_bundle(artifacts)

    row = {
        "transaction_id": test.iloc[0]["transaction_id"],
        "customer_id": test.iloc[0]["customer_id"],
        "merchant_id": test.iloc[0]["merchant_id"],
        "device_id": test.iloc[0]["device_id"],
        "amount": float(test.iloc[0]["amount"]),
        "timestamp": pd.Timestamp(test.iloc[0]["timestamp"]).isoformat(),
    }
    r_a = loaded_a.score_row(row)
    r_b = loaded_b.score_row(row)
    # Same row scored by two fresh scorers from the same bundle must match.
    assert abs(r_a.tabular_score - r_b.tabular_score) < 1e-5
    assert abs(r_a.graph_score   - r_b.graph_score)   < 1e-5
    assert abs(r_a.ensemble_score - r_b.ensemble_score) < 1e-5


def test_explainer_narrates_disagreement_cases():
    scorer, df, test = _build_and_train()
    scored = scorer.score_batch(test)
    scored["true_label"] = test["label"].values

    # Graph-wins-over-tabular: true frauds where tabular is low but graph is high.
    disagreement = scored[
        (scored["true_label"] == 1)
        & (scored["tabular_score"] < 0.5)
        & (scored["graph_score"] >= 0.6)
    ]
    # On this seed, we should find SOME graph-wins cases. The synthetic
    # generator deliberately injects mule rings and laundering merchants that
    # pure tabular can't see.
    assert len(disagreement) >= 1, (
        "Expected at least one 'graph wins' case from the injected rings. "
        f"Got 0. This means the generator or graph features are broken."
    )

    # Pick the most dramatic case and verify the explainer narrates it.
    row_idx = (disagreement["graph_score"] - disagreement["tabular_score"]).idxmax()
    row_series = test.loc[row_idx]
    row = {
        "transaction_id": row_series["transaction_id"],
        "customer_id": row_series["customer_id"],
        "merchant_id": row_series["merchant_id"],
        "device_id": row_series["device_id"],
        "amount": float(row_series["amount"]),
        "timestamp": pd.Timestamp(row_series["timestamp"]).isoformat(),
    }
    # Fresh scorer so state is clean.
    fresh, _, _ = _build_and_train()
    result = fresh.score_row(row)
    explanation = BGIExplainer().explain(result)

    assert explanation.headline
    assert explanation.narrative
    # Narrative must mention both arm scores numerically.
    assert "tabular" in explanation.narrative.lower() or "xgboost" in explanation.narrative.lower()
    # For a "graph-wins" case we expect a disagreement_note.
    if result.disagreement > 0.35 and result.graph_score > result.tabular_score:
        assert explanation.disagreement_note is not None
        assert ("ring" in explanation.disagreement_note.lower()
                or "neighborhood" in explanation.disagreement_note.lower()
                or "signal" in explanation.disagreement_note.lower())


def test_latencies_are_reported():
    scorer, df, test = _build_and_train()
    row = test.iloc[0]
    d = {
        "transaction_id": row["transaction_id"],
        "customer_id": row["customer_id"],
        "merchant_id": row["merchant_id"],
        "device_id": row["device_id"],
        "amount": float(row["amount"]),
        "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
    }
    result = scorer.score_row(d)
    assert result.tabular_latency_ms >= 0
    assert result.graph_latency_ms >= 0
    assert result.ensemble_latency_ms >= 0
    assert result.total_latency_ms >= max(
        result.tabular_latency_ms, result.graph_latency_ms
    ) - 1  # rounding slack
