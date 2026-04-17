"""Hybrid scorer: the production-shaped inference pipeline for BGI.

For each transaction:
    1. Compute tabular features (velocity, entropy) -> XGBoost score
    2. Compute graph features (device hub, merchant in-degree...) -> graph score
    3. Stack both scores through the ensemble meta-learner

Each step is timed so the demo UI can show real latencies. Production
would run 1 and 2 in parallel; we keep this synchronous for clarity.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bgi.features import TabularFeaturePipeline
from bgi.models import GraphArm, StackingEnsemble, TabularArm

log = logging.getLogger(__name__)


@dataclass
class ScoreResult:
    """What the scorer returns for a single transaction."""
    transaction_id: str
    tabular_score: float
    graph_score: float
    ensemble_score: float
    decision: str                       # 'approve', 'review', 'block'
    tabular_latency_ms: float
    graph_latency_ms: float
    ensemble_latency_ms: float
    total_latency_ms: float
    # Disagreement magnitude: how differently did the two arms see this?
    disagreement: float
    # Which arm drove the ensemble's decision?
    dominant_arm: str
    contributions: dict[str, float] = field(default_factory=dict)
    # Optional: the top-k graph features and their values for explanation.
    graph_features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridScorer:
    """Ties the three models together with the feature pipelines."""

    def __init__(
        self,
        tabular_arm: TabularArm,
        graph_arm: GraphArm,
        ensemble: StackingEnsemble,
        tabular_pipe: TabularFeaturePipeline,
        review_threshold: float = 0.3,
        block_threshold: float = 0.7,
    ):
        self.tabular_arm = tabular_arm
        self.graph_arm = graph_arm
        self.ensemble = ensemble
        self.tabular_pipe = tabular_pipe
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold

    # ------------------------------------------------- batch scoring (train/eval)
    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a full dataframe at once. Used for evaluation."""
        # 1. Tabular features + tabular score
        self.tabular_pipe.reset_state()
        X_tab = self.tabular_pipe.transform(df)
        tab_scores = self.tabular_arm.predict_proba(X_tab)

        # 2. Graph score
        graph_scores = self.graph_arm.predict_proba(df)

        # 3. Ensemble
        ens_scores = self.ensemble.predict_proba(tab_scores, graph_scores)

        out = df.copy()
        out["tabular_score"] = tab_scores
        out["graph_score"] = graph_scores
        out["ensemble_score"] = ens_scores
        out["disagreement"] = np.abs(tab_scores - graph_scores)
        return out

    # ------------------------------------------------- single-row scoring (demo)
    def score_row(self, row: dict[str, Any]) -> ScoreResult:
        """Score a single transaction, returning detailed timing & explanation.

        This simulates production inference for the live demo.
        """
        t0 = time.perf_counter()

        # Tabular
        t_a = time.perf_counter()
        X_tab = self.tabular_pipe.transform_row(row).reshape(1, -1)
        tab_score = float(self.tabular_arm.predict_proba(X_tab)[0])
        t_b = time.perf_counter()
        tabular_latency_ms = (t_b - t_a) * 1000.0

        # Graph
        t_c = time.perf_counter()
        row_df = pd.DataFrame([row])
        if "device_id" not in row_df.columns:
            row_df["device_id"] = ""
        graph_score = float(self.graph_arm.predict_proba(row_df)[0])
        graph_feats_arr = self.graph_arm.compute_features_for(row_df)[0]
        t_d = time.perf_counter()
        graph_latency_ms = (t_d - t_c) * 1000.0

        # Ensemble
        t_e = time.perf_counter()
        ens_score = float(
            self.ensemble.predict_proba(
                np.array([tab_score], dtype=np.float32),
                np.array([graph_score], dtype=np.float32),
            )[0]
        )
        contributions = self.ensemble.contributions(tab_score, graph_score)
        t_f = time.perf_counter()
        ensemble_latency_ms = (t_f - t_e) * 1000.0

        # Decision
        if ens_score >= self.block_threshold:
            decision = "block"
        elif ens_score >= self.review_threshold:
            decision = "review"
        else:
            decision = "approve"

        # Now update the feature pipeline so the next transaction sees this one.
        self.tabular_pipe.update_with_row(row)

        # Dominant arm = the one whose score is closer to the ensemble.
        dominant_arm = "graph" if abs(graph_score - ens_score) < abs(tab_score - ens_score) else "tabular"

        total_latency_ms = (time.perf_counter() - t0) * 1000.0

        return ScoreResult(
            transaction_id=str(row.get("transaction_id", "")),
            tabular_score=tab_score,
            graph_score=graph_score,
            ensemble_score=ens_score,
            decision=decision,
            tabular_latency_ms=tabular_latency_ms,
            graph_latency_ms=graph_latency_ms,
            ensemble_latency_ms=ensemble_latency_ms,
            total_latency_ms=total_latency_ms,
            disagreement=abs(tab_score - graph_score),
            dominant_arm=dominant_arm,
            contributions=contributions,
            graph_features={
                name: float(val)
                for name, val in zip(
                    GraphArm.feature_names, graph_feats_arr, strict=True
                )
            },
        )

    # ----------------------------------------------------- save / load bundle
    def save_bundle(self, artifacts_dir: str | Path) -> None:
        d = Path(artifacts_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.tabular_arm.save(d / "xgb_model.json")
        self.graph_arm.save(d / "graph_model.joblib")
        self.ensemble.save(d / "ensemble.joblib")
        import joblib
        joblib.dump(self.tabular_pipe, d / "feature_pipeline.joblib")
        joblib.dump(
            {
                "review_threshold": self.review_threshold,
                "block_threshold": self.block_threshold,
            },
            d / "scorer_config.joblib",
        )
        log.info("Saved scorer bundle to %s", d)

    @classmethod
    def load_bundle(cls, artifacts_dir: str | Path) -> "HybridScorer":
        import joblib
        d = Path(artifacts_dir)
        tab = TabularArm()
        # Handle both xgb .json and sklearn .joblib
        if (d / "xgb_model.json").exists():
            tab.load(d / "xgb_model.json")
        else:
            tab.load(d / "xgb_model.joblib")
        graph = GraphArm().load(d / "graph_model.joblib")
        ens = StackingEnsemble().load(d / "ensemble.joblib")
        pipe = joblib.load(d / "feature_pipeline.joblib")
        # The pipeline's __getstate__ only persists the 'fit-time' known_*
        # sets; the streaming rolling state is intentionally left empty so the
        # reloaded scorer starts fresh. No extra rehydration needed.
        cfg = joblib.load(d / "scorer_config.joblib")
        return cls(tab, graph, ens, pipe, **cfg)
