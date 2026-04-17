"""Unit tests for the models layer."""
from __future__ import annotations

import numpy as np
import pytest

from bgi.data.synthetic import GeneratorConfig, TransactionGenerator
from bgi.data.splits import time_aware_split
from bgi.features import TabularFeaturePipeline
from bgi.models import GraphArm, StackingEnsemble, TabularArm


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Return a minimal trained scorer-like bundle + data for downstream tests."""
    cfg = GeneratorConfig(
        n_customers=200,
        n_merchants=60,
        n_devices=160,
        n_days=20,
        n_individual_fraudsters=10,
        n_velocity_bursts=5,
        n_mule_rings=4,
        n_device_collusion_rings=3,
        n_laundering_merchants=2,
        seed=13,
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

    t_val = tab.predict_proba(Xvl)
    g_val = gr.predict_proba(val)
    ens = StackingEnsemble().fit(t_val, g_val, val["label"].values.astype(np.int32))

    t_te = tab.predict_proba(Xte)
    g_te = gr.predict_proba(test)
    e_te = ens.predict_proba(t_te, g_te)

    return {
        "tab": tab, "graph": gr, "ens": ens, "pipe": pipe,
        "test": test, "X_test_tab": Xte,
        "tab_test": t_te, "graph_test": g_te, "ens_test": e_te,
    }


def test_all_arms_produce_valid_probabilities(trained):
    for name in ["tab_test", "graph_test", "ens_test"]:
        scores = trained[name]
        assert scores.dtype == np.float32
        assert ((scores >= 0.0) & (scores <= 1.0)).all(), f"{name} out of [0,1]"


def test_models_beat_random_baseline(trained):
    from sklearn.metrics import roc_auc_score

    y = trained["test"]["label"].values.astype(np.int32)

    # The test set must have both classes for AUC to be defined.
    assert y.min() == 0 and y.max() == 1, "test set missing a class"

    auc_tab = roc_auc_score(y, trained["tab_test"])
    auc_gr = roc_auc_score(y, trained["graph_test"])
    auc_en = roc_auc_score(y, trained["ens_test"])

    # Sanity: every model meaningfully better than random.
    assert auc_tab > 0.65, f"tabular AUC too low: {auc_tab}"
    assert auc_gr > 0.65, f"graph AUC too low: {auc_gr}"
    assert auc_en > 0.65, f"ensemble AUC too low: {auc_en}"


def test_ensemble_improves_over_or_matches_arms(trained):
    """Ensemble AUC-PR should be >= the MIN of the two arms.

    A perfect stacker always beats both arms; a reasonable one at least
    beats the weaker one. We assert the weaker condition for stability
    under small test sets.
    """
    from sklearn.metrics import average_precision_score

    y = trained["test"]["label"].values.astype(np.int32)
    ap_tab = average_precision_score(y, trained["tab_test"])
    ap_gr = average_precision_score(y, trained["graph_test"])
    ap_en = average_precision_score(y, trained["ens_test"])

    # Stacker should do at least as well as the weaker arm, typically much better.
    assert ap_en >= min(ap_tab, ap_gr) - 0.02, (
        f"Ensemble AP {ap_en:.3f} underperforms min(tab={ap_tab:.3f}, graph={ap_gr:.3f})"
    )


def test_ensemble_contributions_decompose(trained):
    """contributions() output must sum (with intercept) to the logit."""
    import math

    ens = trained["ens"]
    tab = 0.35
    gr = 0.82
    contrib = ens.contributions(tab, gr)
    logit_reconstructed = (
        contrib["tabular_contribution"]
        + contrib["graph_contribution"]
        + contrib["interaction_contribution"]
        + contrib["intercept"]
    )
    # And actual prob from predict_proba
    prob_actual = float(
        ens.predict_proba(np.array([tab]), np.array([gr]))[0]
    )
    prob_reconstructed = 1 / (1 + math.exp(-logit_reconstructed))
    assert abs(prob_actual - prob_reconstructed) < 1e-4, (
        f"Contributions don't decompose: actual={prob_actual}, "
        f"reconstructed={prob_reconstructed}"
    )


def test_graph_arm_fires_on_device_ring(trained):
    """The graph features should elevate for txns on a heavily-shared device.

    We build a synthetic case where a device is shared across many customers
    and check the graph features reflect it.
    """
    import pandas as pd

    graph = trained["graph"]
    # Create a single test row for a customer/merchant/device; we need the
    # device to exist in the trained history for features to be populated.
    hist = graph._history_df
    # Pick the device with the highest customer count in the trained history.
    dev_counts = hist.groupby("device_id")["customer_id"].nunique().sort_values(ascending=False)
    if len(dev_counts) == 0 or dev_counts.iloc[0] < 3:
        pytest.skip("No shared device in this seed's history")

    hot_device = dev_counts.index[0]
    # Any customer + any merchant from history.
    any_cust = hist["customer_id"].iloc[0]
    any_merch = hist["merchant_id"].iloc[0]

    row = pd.DataFrame([{
        "customer_id": any_cust,
        "merchant_id": any_merch,
        "device_id": hot_device,
        "amount": 100.0,
        "timestamp": "2024-02-01",
    }])
    feats = graph.compute_features_for(row)[0]
    # dev_customer_count is index 4 in GRAPH_FEATURE_NAMES
    assert feats[4] == dev_counts.iloc[0]
    assert feats[4] >= 3
