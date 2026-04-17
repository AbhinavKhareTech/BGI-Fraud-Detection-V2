"""Tabular feature engineering for the XGBoost arm.

Design goals:
    1. LEAKAGE-SAFE. Each feature for row t uses only rows with timestamp < t.
       We implement this by sorting chronologically and using expanding /
       rolling windows per customer.
    2. FAST. We fit statistics on train only. At inference time we update
       small in-memory counters per customer/merchant/device.
    3. STATELESS-AT-SERVE. The `transform_row` method takes just the current
       transaction + a small state dict and produces a feature vector.

This is deliberately a simple, auditable implementation — not a feature store.
In production you would replace this with Feast or similar.
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


FEATURE_NAMES = [
    "amount",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    # Customer velocity.
    "cust_tx_count_1h",
    "cust_tx_count_24h",
    "cust_tx_count_168h",
    "cust_amt_sum_1h",
    "cust_amt_sum_24h",
    "cust_amt_sum_168h",
    # Customer merchant/device entropy-ish signals.
    "cust_unique_merchants_168h",
    "cust_unique_devices_168h",
    "cust_amt_ratio_to_mean_24h",
    # Merchant-side signals.
    "merch_tx_count_24h",
    "merch_unique_customers_24h",
    "merch_avg_amt_24h",
    # Device-side signals (all 0 if device column absent).
    "dev_tx_count_24h",
    "dev_unique_customers_24h",
    # Flags.
    "is_new_customer",
    "is_new_merchant",
    "is_new_device",
]


@dataclass
class _CustomerState:
    """Rolling window of recent transactions for a single customer."""
    tx_times: deque = field(default_factory=lambda: deque(maxlen=2000))
    tx_amounts: deque = field(default_factory=lambda: deque(maxlen=2000))
    tx_merchants: deque = field(default_factory=lambda: deque(maxlen=2000))
    tx_devices: deque = field(default_factory=lambda: deque(maxlen=2000))


@dataclass
class _EntityState:
    """Rolling window of recent transactions for a merchant or device."""
    tx_times: deque = field(default_factory=lambda: deque(maxlen=5000))
    tx_amounts: deque = field(default_factory=lambda: deque(maxlen=5000))
    tx_customers: deque = field(default_factory=lambda: deque(maxlen=5000))


class TabularFeaturePipeline:
    """Streaming-style feature pipeline.

    Fit on the training split (just learns which entities exist and basic
    stats). Then `transform(df)` walks the df chronologically and emits
    feature rows. Internally keeps a `_state` dict that can also be used for
    single-row inference via `transform_row`.
    """

    feature_names: list[str] = FEATURE_NAMES

    def __init__(self) -> None:
        self._customer_state: dict[str, _CustomerState] = defaultdict(_CustomerState)
        self._merchant_state: dict[str, _EntityState] = defaultdict(_EntityState)
        self._device_state: dict[str, _EntityState] = defaultdict(_EntityState)
        self._known_customers: set[str] = set()
        self._known_merchants: set[str] = set()
        self._known_devices: set[str] = set()
        self._fit_done = False

    # ------------------------------------------------------------ public API
    def fit(self, df: pd.DataFrame) -> "TabularFeaturePipeline":
        """'Fit' means: learn the universe of known customers/merchants/
        devices from the training data so we can emit is_new_* flags at
        inference time. Does NOT compute rolling features here — those are
        only materialized when `transform` is called."""
        self._known_customers = set(df["customer_id"].astype(str))
        self._known_merchants = set(df["merchant_id"].astype(str))
        if "device_id" in df.columns:
            self._known_devices = set(df["device_id"].dropna().astype(str))
        self._fit_done = True
        log.info(
            "Feature pipeline fitted: %d customers, %d merchants, %d devices.",
            len(self._known_customers), len(self._known_merchants), len(self._known_devices),
        )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Walk df chronologically and emit a (N, F) feature matrix.

        IMPORTANT: this mutates internal state. Call `reset_state` before
        transforming a fresh split if you want to isolate it.
        """
        df = df.sort_values("timestamp").reset_index(drop=True)
        feats = np.zeros((len(df), len(FEATURE_NAMES)), dtype=np.float32)

        ts_arr = df["timestamp"].values.astype("datetime64[s]").astype(np.int64)
        cust_arr = df["customer_id"].astype(str).to_numpy()
        merch_arr = df["merchant_id"].astype(str).to_numpy()
        has_device = "device_id" in df.columns
        dev_arr = (
            df["device_id"].astype(str).to_numpy()
            if has_device
            else np.array([""] * len(df))
        )
        amt_arr = df["amount"].to_numpy(dtype=np.float32)

        for i in range(len(df)):
            t = int(ts_arr[i])
            cust = cust_arr[i]
            merch = merch_arr[i]
            dev = dev_arr[i] if has_device else ""
            amt = float(amt_arr[i])

            feats[i] = self._featurize_one(
                t=t, cust=cust, merch=merch, dev=dev, amt=amt, has_device=has_device,
            )
            # THEN update state (so the current row never sees itself).
            self._update_state(t=t, cust=cust, merch=merch, dev=dev, amt=amt)

        return feats

    def transform_row(self, row: dict[str, Any]) -> np.ndarray:
        """Single-row inference. Does NOT update state."""
        ts = pd.Timestamp(row["timestamp"])
        t = int(ts.value // 10**9)
        cust = str(row["customer_id"])
        merch = str(row["merchant_id"])
        dev = str(row.get("device_id") or "")
        has_device = bool(dev)
        amt = float(row["amount"])

        return self._featurize_one(
            t=t, cust=cust, merch=merch, dev=dev, amt=amt, has_device=has_device,
        )

    def update_with_row(self, row: dict[str, Any]) -> None:
        """Update internal state after a scored transaction (for streaming)."""
        ts = pd.Timestamp(row["timestamp"])
        t = int(ts.value // 10**9)
        self._update_state(
            t=t,
            cust=str(row["customer_id"]),
            merch=str(row["merchant_id"]),
            dev=str(row.get("device_id") or ""),
            amt=float(row["amount"]),
        )

    def reset_state(self) -> None:
        self._customer_state.clear()
        self._merchant_state.clear()
        self._device_state.clear()

    # ------------------------------------------------------------ internals
    @staticmethod
    def _count_within(times: deque, t_now: int, window_secs: int) -> int:
        if not times:
            return 0
        cutoff = t_now - window_secs
        # deque is ordered by insertion time == chronological time.
        # Linear scan from the back is fine for our window sizes.
        count = 0
        for t in reversed(times):
            if t >= cutoff:
                count += 1
            else:
                break
        return count

    @staticmethod
    def _sum_within(
        times: deque, values: deque, t_now: int, window_secs: int
    ) -> float:
        if not times:
            return 0.0
        cutoff = t_now - window_secs
        total = 0.0
        for t, v in zip(reversed(times), reversed(values)):
            if t >= cutoff:
                total += float(v)
            else:
                break
        return total

    @staticmethod
    def _unique_within(
        times: deque, keys: deque, t_now: int, window_secs: int
    ) -> int:
        if not times:
            return 0
        cutoff = t_now - window_secs
        seen: set = set()
        for t, k in zip(reversed(times), reversed(keys)):
            if t >= cutoff:
                seen.add(k)
            else:
                break
        return len(seen)

    def _featurize_one(
        self,
        *,
        t: int,
        cust: str,
        merch: str,
        dev: str,
        amt: float,
        has_device: bool,
    ) -> np.ndarray:
        f = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        f[0] = amt
        f[1] = float(np.log1p(max(amt, 0.0)))

        ts_pd = pd.Timestamp(t, unit="s")
        f[2] = ts_pd.hour
        f[3] = ts_pd.dayofweek
        f[4] = 1.0 if ts_pd.dayofweek >= 5 else 0.0

        cs = self._customer_state.get(cust)
        if cs is not None:
            f[5] = self._count_within(cs.tx_times, t, 3600)
            f[6] = self._count_within(cs.tx_times, t, 86400)
            f[7] = self._count_within(cs.tx_times, t, 7 * 86400)
            f[8] = self._sum_within(cs.tx_times, cs.tx_amounts, t, 3600)
            f[9] = self._sum_within(cs.tx_times, cs.tx_amounts, t, 86400)
            f[10] = self._sum_within(cs.tx_times, cs.tx_amounts, t, 7 * 86400)
            f[11] = self._unique_within(cs.tx_times, cs.tx_merchants, t, 7 * 86400)
            f[12] = self._unique_within(cs.tx_times, cs.tx_devices, t, 7 * 86400)
            # Ratio feature: current amount vs customer's 24h mean.
            n_24h = f[6]
            if n_24h > 0:
                mean_24h = f[9] / n_24h
                f[13] = amt / max(mean_24h, 1.0)
            else:
                f[13] = 1.0
        else:
            f[13] = 1.0

        ms = self._merchant_state.get(merch)
        if ms is not None:
            f[14] = self._count_within(ms.tx_times, t, 86400)
            f[15] = self._unique_within(ms.tx_times, ms.tx_customers, t, 86400)
            n = f[14]
            if n > 0:
                sum_amt = self._sum_within(ms.tx_times, ms.tx_amounts, t, 86400)
                f[16] = sum_amt / n

        if has_device:
            ds = self._device_state.get(dev)
            if ds is not None:
                f[17] = self._count_within(ds.tx_times, t, 86400)
                f[18] = self._unique_within(ds.tx_times, ds.tx_customers, t, 86400)

        f[19] = 0.0 if cust in self._known_customers else 1.0
        f[20] = 0.0 if merch in self._known_merchants else 1.0
        f[21] = 0.0 if (dev in self._known_devices or not has_device) else 1.0

        return f

    def _update_state(
        self,
        *,
        t: int,
        cust: str,
        merch: str,
        dev: str,
        amt: float,
    ) -> None:
        cs = self._customer_state[cust]
        cs.tx_times.append(t)
        cs.tx_amounts.append(amt)
        cs.tx_merchants.append(merch)
        cs.tx_devices.append(dev)

        ms = self._merchant_state[merch]
        ms.tx_times.append(t)
        ms.tx_amounts.append(amt)
        ms.tx_customers.append(cust)

        if dev:
            ds = self._device_state[dev]
            ds.tx_times.append(t)
            ds.tx_amounts.append(amt)
            ds.tx_customers.append(cust)

    # ----------------------------------------------------- serialization
    def __getstate__(self) -> dict:
        # We only persist the 'fit-time' data. State is runtime-only.
        return {
            "_known_customers": self._known_customers,
            "_known_merchants": self._known_merchants,
            "_known_devices": self._known_devices,
            "_fit_done": self._fit_done,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__()  # type: ignore[misc]
        self.__dict__.update(state)
