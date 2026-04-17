"""Unit tests for the data + feature layer."""
from __future__ import annotations

import pandas as pd
import pytest

from bgi.data import TransactionSchema, load_transactions, time_aware_split
from bgi.data.synthetic import GeneratorConfig, TransactionGenerator
from bgi.features import TabularFeaturePipeline


@pytest.fixture(scope="module")
def small_df(tmp_path_factory):
    cfg = GeneratorConfig(
        n_customers=100,
        n_merchants=40,
        n_devices=80,
        n_days=14,
        n_individual_fraudsters=5,
        n_velocity_bursts=2,
        n_mule_rings=2,
        n_device_collusion_rings=2,
        n_laundering_merchants=1,
        seed=7,
    )
    df = TransactionGenerator(cfg).generate().drop(columns=["_archetype"])
    path = tmp_path_factory.mktemp("data") / "tx.csv"
    df.to_csv(path, index=False)
    return path


def test_loader_auto_detects_canonical_schema(small_df):
    df, schema = load_transactions(small_df)
    assert schema.customer_id == "customer_id"
    assert schema.merchant_id == "merchant_id"
    assert schema.label == "is_fraud"
    assert "timestamp" in df.columns
    assert df["label"].isin([0, 1]).all()
    assert len(df) > 0
    # Label rate must be in a sensible range
    assert 0.01 < df["label"].mean() < 0.6


def test_loader_detects_paysim_like_schema(tmp_path):
    """PaySim convention: nameOrig, nameDest, isFraud, step."""
    df_in = pd.DataFrame({
        "step": [1, 2, 3, 4, 5],
        "nameOrig": ["C1", "C2", "C1", "C3", "C2"],
        "nameDest": ["M1", "M2", "M1", "M3", "M1"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
        "isFraud": [0, 0, 1, 0, 1],
    })
    path = tmp_path / "tx.csv"
    df_in.to_csv(path, index=False)
    df, schema = load_transactions(path)
    assert schema.customer_id == "nameOrig"
    assert schema.merchant_id == "nameDest"
    assert schema.label == "isFraud"
    assert len(df) == 5


def test_time_aware_split_is_chronological(small_df):
    df, _ = load_transactions(small_df)
    train, val, test = time_aware_split(df, val_fraction=0.2, test_fraction=0.2)
    # Train must end before val starts, val must end before test starts.
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(val) + len(test) == len(df)


def test_feature_pipeline_no_leakage(small_df):
    """Feature for row t must only use rows < t.

    Concretely: the velocity-1h count for the FIRST transaction ever should be 0.
    """
    df, _ = load_transactions(small_df)
    pipe = TabularFeaturePipeline().fit(df)
    X = pipe.transform(df)

    assert X.shape[0] == len(df)
    assert X.shape[1] == len(TabularFeaturePipeline.feature_names)

    # cust_tx_count_1h is index 5 in FEATURE_NAMES
    # For the earliest txn of each customer, their count must be 0.
    # We check this on the very first row of the sorted df.
    assert X[0, 5] == 0.0
    assert X[0, 6] == 0.0
    assert X[0, 7] == 0.0


def test_feature_pipeline_single_row_matches_batch(small_df):
    df, _ = load_transactions(small_df)
    pipe = TabularFeaturePipeline().fit(df)
    # Walk the first N rows in batch
    batch = pipe.transform(df.head(50))

    # Now re-do row-by-row
    pipe2 = TabularFeaturePipeline().fit(df)
    rows = []
    for _, r in df.head(50).iterrows():
        feat = pipe2.transform_row(r.to_dict())
        pipe2.update_with_row(r.to_dict())
        rows.append(feat)

    import numpy as np
    single = np.vstack(rows)
    # They should match exactly (same ordering, same state machine).
    assert np.allclose(batch, single, atol=1e-5)
