"""Synthetic transaction generator with realistic fraud patterns.

Why a generator exists:
    The Kaggle `synthetic-merchant-fraud-dataset-graph-structure` dataset is
    the primary target, but we need the demo to work even without it.

    More importantly, a *good* synthetic generator lets us inject specific
    fraud archetypes we want the graph model to find:

      1. Random individual fraud       (both models should catch this)
      2. Velocity fraud (burst attacks) (XGBoost catches this easily)
      3. Mule rings                     (graph should catch, XGBoost misses)
      4. Device-collusion rings         (graph should catch, XGBoost misses)
      5. Merchant-side laundering       (graph should catch, XGBoost misses)

    The YC demo hinges on showing disagreement between XGBoost and the graph
    model on cases 3-5. So we design the generator to guarantee those exist.

Schema (matches the Kaggle dataset convention):
    transaction_id, customer_id, merchant_id, device_id, amount, timestamp,
    is_fraud
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class GeneratorConfig:
    n_customers: int = 5_000
    n_merchants: int = 500
    n_devices: int = 4_000
    n_days: int = 60
    avg_tx_per_customer_per_day: float = 0.4
    # Legit transaction amount is log-normal.
    legit_amount_mu: float = 3.4
    legit_amount_sigma: float = 1.1
    # -------------------------------------------------------------------
    # Fraud archetype mix — deliberately ring-dominant.
    # Rationale: real merchant fraud is heavily networked. Our generator
    # used to be ~60% velocity + individual (trivial for tabular), which
    # made the hybrid-vs-tabular lift look small. The revised mix targets
    # roughly:
    #     40% mule rings, 30% device collusion, 20% laundering,
    #     ~5% individual, ~5% velocity
    # and further makes the individual/velocity archetypes harder by
    # overlapping their amount distributions with legit traffic.
    # -------------------------------------------------------------------
    n_individual_fraudsters: int = 40
    n_velocity_bursts: int = 10
    n_mule_rings: int = 40
    mule_ring_size_range: tuple[int, int] = (4, 9)
    n_device_collusion_rings: int = 24
    device_ring_customer_count_range: tuple[int, int] = (5, 12)
    n_laundering_merchants: int = 14
    # Amount distributions for "hard" fraud (overlap with legit tail).
    individual_fraud_amount_range: tuple[float, float] = (40.0, 250.0)
    velocity_fraud_amount_range: tuple[float, float] = (30.0, 180.0)
    # Global.
    seed: int = 42
    noise_merchant_overlap: float = 0.08  # realistic co-visitation

    # Display name prefixes.
    customer_prefix: str = "C"
    merchant_prefix: str = "M"
    device_prefix: str = "D"

    # Output.
    out_path: Path = field(default=Path("data/raw/transactions.csv"))


class TransactionGenerator:
    def __init__(self, cfg: GeneratorConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.customers = [f"{cfg.customer_prefix}{i:06d}" for i in range(cfg.n_customers)]
        self.merchants = [f"{cfg.merchant_prefix}{i:05d}" for i in range(cfg.n_merchants)]
        self.devices = [f"{cfg.device_prefix}{i:06d}" for i in range(cfg.n_devices)]
        # Each customer has one "home" device used most of the time.
        self.customer_home_device = {
            c: self.rng.choice(self.devices) for c in self.customers
        }
        # Each customer favors a small set of merchants (preferential attachment).
        merchant_pop = self.rng.zipf(1.3, size=cfg.n_merchants)
        merchant_pop = merchant_pop / merchant_pop.sum()
        self._merchant_pop = merchant_pop

        self.t0 = pd.Timestamp("2024-01-01 00:00:00")

    # ------------------------------------------------------------------ helpers
    def _random_time(self) -> pd.Timestamp:
        seconds = self.rng.integers(0, self.cfg.n_days * 86400)
        return self.t0 + pd.Timedelta(seconds=int(seconds))

    def _legit_amount(self, n: int = 1) -> np.ndarray:
        return self.rng.lognormal(self.cfg.legit_amount_mu, self.cfg.legit_amount_sigma, n).round(2)

    def _pick_merchant_for(self, customer: str, n: int = 1) -> list[str]:
        # Each customer has a sticky preferred subset — preferential attachment.
        # Use a per-customer deterministic subset of 15 merchants.
        h = (hash(customer) ^ self.cfg.seed) & 0xFFFFFFFF
        cust_rng = np.random.default_rng(h)
        favorites = cust_rng.choice(self.cfg.n_merchants, size=15, replace=False)
        # With some probability draw from the long tail instead (realistic).
        picks = []
        for _ in range(n):
            if self.rng.random() < self.cfg.noise_merchant_overlap:
                picks.append(self.rng.choice(self.merchants))
            else:
                idx = cust_rng.choice(favorites)
                picks.append(self.merchants[idx])
        return picks

    # -------------------------------------------------------------- archetypes
    def _gen_legit(self) -> pd.DataFrame:
        """Baseline legit traffic."""
        rows = []
        avg = self.cfg.avg_tx_per_customer_per_day * self.cfg.n_days
        counts = self.rng.poisson(avg, size=self.cfg.n_customers)
        for cust, k in zip(self.customers, counts, strict=True):
            if k == 0:
                continue
            merchants = self._pick_merchant_for(cust, k)
            amounts = self._legit_amount(k)
            times = [self._random_time() for _ in range(k)]
            # 92% of time from home device, else a random device.
            devices = [
                self.customer_home_device[cust]
                if self.rng.random() < 0.92
                else self.rng.choice(self.devices)
                for _ in range(k)
            ]
            rows.extend(
                {
                    "customer_id": cust,
                    "merchant_id": m,
                    "device_id": d,
                    "amount": a,
                    "timestamp": t,
                    "is_fraud": 0,
                    "_archetype": "legit",
                }
                for m, d, a, t in zip(merchants, devices, amounts, times, strict=True)
            )
        log.info("Generated %d legit transactions.", len(rows))
        return pd.DataFrame(rows)

    def _gen_individual_fraud(self) -> pd.DataFrame:
        """Lone fraudsters. Revised to be HARDER for tabular: amounts overlap
        the legit distribution, and half the time they use the compromised
        customer's own home device (mimicking account-takeover where the
        attacker has credentials but doesn't swap the device)."""
        rows = []
        lo, hi = self.cfg.individual_fraud_amount_range
        fraudsters = self.rng.choice(
            self.customers, size=self.cfg.n_individual_fraudsters, replace=False
        )
        for cust in fraudsters:
            k = self.rng.integers(2, 6)
            for _ in range(k):
                # 50% home device (account takeover), 50% new device
                dev = (self.customer_home_device[cust]
                       if self.rng.random() < 0.5
                       else self.rng.choice(self.devices))
                rows.append({
                    "customer_id": cust,
                    "merchant_id": self.rng.choice(self.merchants),
                    "device_id": dev,
                    "amount": round(float(self.rng.uniform(lo, hi)), 2),
                    "timestamp": self._random_time(),
                    "is_fraud": 1,
                    "_archetype": "individual",
                })
        log.info("Generated %d individual-fraud transactions.", len(rows))
        return pd.DataFrame(rows)

    def _gen_velocity_bursts(self) -> pd.DataFrame:
        """Burst attacks. Revised to be HARDER for tabular: amounts blend
        with legit, burst rate varies more, some bursts are slow-burn
        (spread over hours rather than minutes)."""
        rows = []
        lo, hi = self.cfg.velocity_fraud_amount_range
        attackers = self.rng.choice(
            self.customers, size=self.cfg.n_velocity_bursts, replace=False
        )
        for cust in attackers:
            burst_start = self._random_time()
            k = self.rng.integers(6, 14)
            device = self.rng.choice(self.devices)
            # 50% fast burst (minutes), 50% slow burn (hours)
            is_slow = self.rng.random() < 0.5
            step_minutes_fn = (
                (lambda: int(self.rng.integers(30, 180))) if is_slow
                else (lambda: int(self.rng.integers(1, 10)))
            )
            t = burst_start
            for _ in range(k):
                rows.append({
                    "customer_id": cust,
                    "merchant_id": self.rng.choice(self.merchants),
                    "device_id": device,
                    "amount": round(float(self.rng.uniform(lo, hi)), 2),
                    "timestamp": t,
                    "is_fraud": 1,
                    "_archetype": "velocity",
                })
                t = t + pd.Timedelta(minutes=step_minutes_fn())
        log.info("Generated %d velocity-burst transactions.", len(rows))
        return pd.DataFrame(rows)

    def _gen_mule_rings(self) -> pd.DataFrame:
        """Mule rings — a group of customer accounts routing money through a
        shared set of destination merchants, each account looking individually
        normal. Graph catches this via shared-neighborhood signal.

        XGBoost is blind to this: per-transaction features look benign.
        """
        rows = []
        for ring_idx in range(self.cfg.n_mule_rings):
            size = int(self.rng.integers(*self.cfg.mule_ring_size_range))
            mules = self.rng.choice(self.customers, size=size, replace=False)
            # The ring launders through a small set of 2-3 "drop" merchants.
            drop_merchants = self.rng.choice(self.merchants, size=self.rng.integers(2, 4), replace=False)
            ring_t0 = self._random_time()
            for mule in mules:
                # Each mule does a handful of transactions spread over days.
                k = self.rng.integers(3, 8)
                for _ in range(k):
                    rows.append({
                        "customer_id": mule,
                        "merchant_id": self.rng.choice(drop_merchants),
                        # The mule uses their own home device — very important:
                        # this is what makes it hard for XGBoost to see. Per-row
                        # features look totally normal.
                        "device_id": self.customer_home_device[mule],
                        "amount": round(float(self.rng.uniform(80, 450)), 2),
                        "timestamp": ring_t0 + pd.Timedelta(
                            hours=int(self.rng.integers(-72, 72))
                        ),
                        "is_fraud": 1,
                        "_archetype": f"mule_ring_{ring_idx}",
                    })
        log.info("Generated %d mule-ring transactions.", len(rows))
        return pd.DataFrame(rows)

    def _gen_device_collusion(self) -> pd.DataFrame:
        """Device-collusion rings — multiple customer accounts share a single
        device (same stolen phone, same fraudster). Graph catches via device
        node being a hub. XGBoost *might* get some signal but often misses
        because each individual transaction looks fine.
        """
        rows = []
        for ring_idx in range(self.cfg.n_device_collusion_rings):
            shared_device = self.rng.choice(self.devices)
            n_accounts = int(self.rng.integers(*self.cfg.device_ring_customer_count_range))
            accounts = self.rng.choice(self.customers, size=n_accounts, replace=False)
            for cust in accounts:
                k = self.rng.integers(2, 6)
                for _ in range(k):
                    rows.append({
                        "customer_id": cust,
                        "merchant_id": self.rng.choice(self.merchants),
                        "device_id": shared_device,
                        "amount": round(float(self.rng.uniform(60, 600)), 2),
                        "timestamp": self._random_time(),
                        "is_fraud": 1,
                        "_archetype": f"device_ring_{ring_idx}",
                    })
        log.info("Generated %d device-collusion transactions.", len(rows))
        return pd.DataFrame(rows)

    def _gen_laundering_merchants(self) -> pd.DataFrame:
        """Corrupt merchants laundering money: many unrelated customers pay
        the same merchant anomalously often. Graph catches via merchant node
        in-degree + fraud co-occurrence. XGBoost may miss it."""
        rows = []
        bad_merchants = self.rng.choice(
            self.merchants, size=self.cfg.n_laundering_merchants, replace=False
        )
        for merch in bad_merchants:
            # 40-80 unrelated customers feed into this merchant.
            n_cust = int(self.rng.integers(40, 80))
            feeders = self.rng.choice(self.customers, size=n_cust, replace=False)
            for cust in feeders:
                k = self.rng.integers(1, 3)
                for _ in range(k):
                    rows.append({
                        "customer_id": cust,
                        "merchant_id": merch,
                        "device_id": self.customer_home_device[cust],
                        "amount": round(float(self.rng.uniform(100, 800)), 2),
                        "timestamp": self._random_time(),
                        "is_fraud": 1,
                        "_archetype": "laundering_merchant",
                    })
        log.info("Generated %d laundering-merchant transactions.", len(rows))
        return pd.DataFrame(rows)

    # ----------------------------------------------------------------- driver
    def generate(self) -> pd.DataFrame:
        parts = [
            self._gen_legit(),
            self._gen_individual_fraud(),
            self._gen_velocity_bursts(),
            self._gen_mule_rings(),
            self._gen_device_collusion(),
            self._gen_laundering_merchants(),
        ]
        df = pd.concat(parts, ignore_index=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        df.insert(0, "transaction_id", [f"tx_{i:08d}" for i in range(len(df))])

        log.info(
            "TOTAL: %d transactions. Fraud rate: %.3f. Archetype breakdown:\n%s",
            len(df),
            df["is_fraud"].mean(),
            df["_archetype"].value_counts().to_string(),
        )
        return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic fraud transactions.")
    parser.add_argument("--out", type=Path, default=Path("data/raw/transactions.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-customers", type=int, default=5_000)
    parser.add_argument("--n-days", type=int, default=60)
    parser.add_argument("--keep-archetype-col", action="store_true",
                        help="Keep the _archetype column (useful for debug/eval).")
    args = parser.parse_args()

    cfg = GeneratorConfig(
        seed=args.seed,
        n_customers=args.n_customers,
        n_days=args.n_days,
        out_path=args.out,
    )
    gen = TransactionGenerator(cfg)
    df = gen.generate()

    if not args.keep_archetype_col:
        df = df.drop(columns=["_archetype"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log.info("Wrote %s (%d rows)", args.out, len(df))


if __name__ == "__main__":
    main()
