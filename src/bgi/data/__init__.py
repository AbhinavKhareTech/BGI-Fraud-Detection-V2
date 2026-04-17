"""Data layer: loader, schema detection, graph builder, synthetic generator."""
from bgi.data.loader import TransactionSchema, load_transactions
from bgi.data.splits import time_aware_split

__all__ = ["TransactionSchema", "load_transactions", "time_aware_split"]
