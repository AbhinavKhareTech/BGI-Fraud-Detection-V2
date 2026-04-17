"""Stacking ensemble meta-learner.

Input: two scores per transaction (tabular, graph).
Output: a single blended fraud probability.

We use logistic regression for two reasons:
    1. Regulator-friendly: monotonic in each input, auditable.
    2. Robust to the small meta-dataset (# validation rows << # params).

We also expose the learned coefficients so the demo UI can show the user
*why* the ensemble scored higher than either arm alone — e.g., "the graph
arm's contribution: +0.42".
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

log = logging.getLogger(__name__)


class StackingEnsemble:
    """A tiny stacking meta-learner that blends tabular + graph scores."""

    def __init__(self, C: float = 1.0):
        self.C = C
        self.meta: LogisticRegression | None = None
        self._fitted = False

    def fit(
        self,
        tab_scores: np.ndarray,
        graph_scores: np.ndarray,
        y: np.ndarray,
    ) -> "StackingEnsemble":
        X = self._stack(tab_scores, graph_scores)
        self.meta = LogisticRegression(
            C=self.C, class_weight="balanced", max_iter=1000,
        )
        self.meta.fit(X, y)
        self._fitted = True
        log.info(
            "Ensemble fitted. coef=%s, intercept=%.3f",
            self.meta.coef_[0].tolist(), self.meta.intercept_[0],
        )
        return self

    def predict_proba(
        self, tab_scores: np.ndarray, graph_scores: np.ndarray
    ) -> np.ndarray:
        if not self._fitted or self.meta is None:
            raise RuntimeError("Ensemble not fitted.")
        X = self._stack(tab_scores, graph_scores)
        return self.meta.predict_proba(X)[:, 1].astype(np.float32)

    def contributions(
        self, tab_score: float, graph_score: float
    ) -> dict[str, float]:
        """Per-input contributions to the ensemble logit (for the demo UI)."""
        if not self._fitted or self.meta is None:
            raise RuntimeError("Ensemble not fitted.")
        coef = self.meta.coef_[0]
        inter = float(self.meta.intercept_[0])
        Xrow = self._stack(
            np.array([tab_score], dtype=np.float32),
            np.array([graph_score], dtype=np.float32),
        )[0]
        # We engineer simple interpretable "contribution" values in logit
        # space. Feature order in _stack: [tab, graph, tab*graph].
        return {
            "tabular_contribution": float(coef[0] * Xrow[0]),
            "graph_contribution": float(coef[1] * Xrow[1]),
            "interaction_contribution": float(coef[2] * Xrow[2]),
            "intercept": inter,
        }

    @staticmethod
    def _stack(tab: np.ndarray, graph: np.ndarray) -> np.ndarray:
        tab = tab.astype(np.float32).reshape(-1, 1)
        graph = graph.astype(np.float32).reshape(-1, 1)
        interaction = (tab * graph).astype(np.float32)
        return np.hstack([tab, graph, interaction])

    # --------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"meta": self.meta, "C": self.C}, path)

    def load(self, path: str | Path) -> "StackingEnsemble":
        blob = joblib.load(path)
        self.meta = blob["meta"]
        self.C = blob.get("C", 1.0)
        self._fitted = True
        return self
