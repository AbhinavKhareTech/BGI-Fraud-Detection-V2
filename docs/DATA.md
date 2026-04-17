# Data handling

## Schema auto-detection

`src/bgi/data/loader.py` auto-detects the canonical column roles of a
transaction CSV. You don't have to rename anything.

| Canonical role   | Column names that are auto-detected                                     |
|------------------|-------------------------------------------------------------------------|
| `transaction_id` | `transaction_id`, `trans_id`, `txn_id`, `id`, `trans_num`, `TRANSACTION_ID` |
| `customer_id`    | `customer_id`, `user_id`, `account_id`, `nameOrig`, `cc_num`, `card_id`, `client_id`, `sender_id` |
| `merchant_id`    | `merchant_id`, `merchant`, `nameDest`, `TERMINAL_ID`, `terminal_id`, `receiver_id`, `beneficiary_id`, `store_id` |
| `device_id`      | `device_id`, `device`, `Device_ID`, `ip_address`, `ip`, `IP_Address`    |
| `amount`         | `amount`, `amt`, `transaction_amount`, `TX_AMOUNT`, `value`             |
| `timestamp`      | `timestamp`, `trans_date_trans_time`, `TX_DATETIME`, `datetime`, `tx_datetime`, `transaction_date`, `step`, `unix_time` |
| `label`          | `is_fraud`, `isFraud`, `fraud`, `TX_FRAUD`, `label`, `target`           |

Required fields: `customer_id`, `merchant_id`, `amount`, `timestamp`, `label`.
`device_id` is optional (the graph arm still works without it, but loses the
device-hub signal that catches shared-phone rings).

Any other numeric columns in the source CSV are preserved as extra features
with an `x_` prefix.

## Timestamps

The loader handles three common formats:

- **ISO strings** like `2024-05-01 12:34:56`
- **Unix seconds** (numeric > 10⁸)
- **Integer "step" counters** (PaySim-style; each step = 1 hour, anchored at
  `2024-01-01`)

## Using the Kaggle dataset

```bash
kaggle datasets download -d akashraj121/synthetic-merchant-fraud-dataset-graph-structure
unzip synthetic-merchant-fraud-dataset-graph-structure.zip -d data/raw/
# Now data/raw/ contains the CSV(s) — the loader will find them.
```

Then:

```bash
python scripts/train.py
```

## Using your own data

If you have a CSV with non-standard column names, pass an explicit
`TransactionSchema`:

```python
from bgi.data import TransactionSchema, load_transactions

schema = TransactionSchema(
    transaction_id="my_txn_id",
    customer_id="card_number",
    merchant_id="mcc_id",
    device_id="browser_fingerprint",
    amount="value_usd",
    timestamp="ts",
    label="is_fraud_flag",
)
df, _ = load_transactions("my_data.csv", schema=schema)
```

## Generating synthetic data

`scripts/generate_synthetic_data.py` produces the same canonical schema with
five distinct fraud archetypes injected. The `--keep-archetype-col` flag
preserves a `_archetype` column useful for debugging but normally dropped.

```bash
python scripts/generate_synthetic_data.py --n-customers 5000 --n-days 60 --seed 42
```
