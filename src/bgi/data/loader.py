"""Transaction loader with schema auto-detection.

The Kaggle `synthetic-merchant-fraud-dataset-graph-structure` dataset, like
most graph-oriented fraud datasets, has columns for:
    - a transaction id
    - a customer / user / account identifier
    - a merchant identifier
    - (often) a device / terminal / IP identifier
    - a transaction amount
    - a timestamp
    - a binary fraud label

Column naming varies across datasets (customer_id vs user_id vs nameOrig, etc).
This loader auto-detects the most likely column for each role. You can also
pass an explicit `TransactionSchema` to override detection.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


# Candidate column names, ordered by preference.
_CANDIDATES = {
    "transaction_id": [
        "transaction_id", "trans_id", "txn_id", "id", "trans_num", "TRANSACTION_ID",
    ],
    "customer_id": [
        "customer_id", "user_id", "account_id", "nameOrig", "CUSTOMER_ID",
        "cc_num", "card_id", "client_id", "sender_id",
    ],
    "merchant_id": [
        "merchant_id", "merchant", "nameDest", "TERMINAL_ID", "terminal_id",
        "receiver_id", "beneficiary_id", "store_id",
    ],
    "device_id": [
        "device_id", "device", "Device_ID", "ip_address", "ip", "IP_Address",
    ],
    "amount": [
        "amount", "amt", "transaction_amount", "TX_AMOUNT", "value",
    ],
    "timestamp": [
        "timestamp", "trans_date_trans_time", "TX_DATETIME", "datetime",
        "tx_datetime", "transaction_date", "step", "unix_time",
    ],
    "label": [
        "is_fraud", "isFraud", "fraud", "TX_FRAUD", "label", "target",
    ],
}


@dataclass
class TransactionSchema:
    """Canonical transaction schema. Any columns beyond these are kept as
    extra tabular features."""
    transaction_id: str
    customer_id: str
    merchant_id: str
    amount: str
    timestamp: str
    label: str
    device_id: str | None = None

    @classmethod
    def detect(cls, df: pd.DataFrame) -> "TransactionSchema":
        """Auto-detect columns by first match."""
        cols_lower = {c.lower(): c for c in df.columns}
        picked: dict[str, str | None] = {}

        for role, candidates in _CANDIDATES.items():
            found: str | None = None
            for cand in candidates:
                if cand in df.columns:
                    found = cand
                    break
                if cand.lower() in cols_lower:
                    found = cols_lower[cand.lower()]
                    break
            picked[role] = found

        # Required fields
        required = ["customer_id", "merchant_id", "amount", "timestamp", "label"]
        missing = [r for r in required if picked[r] is None]
        if missing:
            raise ValueError(
                f"Could not auto-detect columns for: {missing}. "
                f"Available columns: {list(df.columns)}. "
                f"Pass an explicit TransactionSchema(...) instead."
            )

        # Fill in a synthetic transaction_id if needed
        if picked["transaction_id"] is None:
            picked["transaction_id"] = "__row_index__"

        return cls(
            transaction_id=picked["transaction_id"],  # type: ignore[arg-type]
            customer_id=picked["customer_id"],        # type: ignore[arg-type]
            merchant_id=picked["merchant_id"],        # type: ignore[arg-type]
            device_id=picked["device_id"],
            amount=picked["amount"],                  # type: ignore[arg-type]
            timestamp=picked["timestamp"],            # type: ignore[arg-type]
            label=picked["label"],                    # type: ignore[arg-type]
        )


def load_transactions(
    path: str | Path,
    schema: TransactionSchema | None = None,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, TransactionSchema]:
    """Load a CSV of transactions and normalize it to the canonical schema.

    Returns the (dataframe, schema) tuple. The dataframe has these guaranteed
    columns: transaction_id, customer_id, merchant_id, device_id (maybe NaN),
    amount, timestamp (as pandas datetime), label (int8). Any additional
    columns from the source CSV are preserved with `x_` prefix as extra
    tabular features.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Transaction file not found: {path}\n"
            f"Generate synthetic data with: python scripts/generate_synthetic_data.py"
        )

    log.info("Reading %s ...", path)
    df = pd.read_csv(path, nrows=max_rows)
    log.info("Loaded %d rows, %d columns.", len(df), len(df.columns))

    if schema is None:
        schema = TransactionSchema.detect(df)
        log.info("Auto-detected schema: %s", schema)

    out = pd.DataFrame()

    if schema.transaction_id == "__row_index__":
        out["transaction_id"] = [f"tx_{i}" for i in range(len(df))]
    else:
        out["transaction_id"] = df[schema.transaction_id].astype(str)

    out["customer_id"] = df[schema.customer_id].astype(str)
    out["merchant_id"] = df[schema.merchant_id].astype(str)
    out["device_id"] = (
        df[schema.device_id].astype(str) if schema.device_id else pd.NA
    )
    out["amount"] = pd.to_numeric(df[schema.amount], errors="coerce").astype("float32")

    # Timestamp: handle ints (unix or "step") AND iso strings.
    ts_raw = df[schema.timestamp]
    if pd.api.types.is_numeric_dtype(ts_raw):
        # Heuristic: if looks like seconds since epoch, convert; otherwise treat
        # as an integer "step" (hours since t0) and anchor to 2024-01-01.
        if ts_raw.max() > 10**8:  # unix seconds
            out["timestamp"] = pd.to_datetime(ts_raw, unit="s", errors="coerce")
        else:
            anchor = pd.Timestamp("2024-01-01")
            out["timestamp"] = anchor + pd.to_timedelta(ts_raw, unit="h")
    else:
        out["timestamp"] = pd.to_datetime(ts_raw, errors="coerce")

    out["label"] = df[schema.label].astype("int8")

    # Preserve any extra numeric columns as features with 'x_' prefix.
    used = {
        schema.transaction_id, schema.customer_id, schema.merchant_id,
        schema.device_id, schema.amount, schema.timestamp, schema.label,
    }
    extras = [c for c in df.columns if c not in used and c != "__row_index__"]
    for col in extras:
        if pd.api.types.is_numeric_dtype(df[col]):
            out[f"x_{col}"] = df[col].astype("float32")

    # Final cleanup: drop rows with missing critical fields, sort by time.
    out = out.dropna(subset=["customer_id", "merchant_id", "amount", "timestamp", "label"])
    out = out.sort_values("timestamp").reset_index(drop=True)

    fraud_rate = out["label"].mean()
    log.info("Final: %d rows. Fraud rate: %.4f", len(out), fraud_rate)

    return out, schema
