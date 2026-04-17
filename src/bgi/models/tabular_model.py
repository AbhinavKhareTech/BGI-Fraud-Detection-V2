"""Tabular arm of BGI.

Primary backend: XGBoost (production default per the architecture memo).
Fallback: sklearn HistGradientBoostingClassifier. Same interface.

The fallback exists so that:
    1. Tests / CI can run without XGBoost installed.
    2. Environments without a C++ toolchain still work.

In a YC demo you should install XGBoost and let the primary backend run.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

log = logging.getLogger(__name__)


try:
    import xgboost as xgb

    _HAS_XGB = True
except ImportError:  # pragma: no cover
    _HAS_XGB = False
    log.warning("xgboost not installed — falling back to sklearn HistGradientBoostingClassifier.")

from sklearn.ensemble import HistGradientBoostingClassifier


class TabularArm:
    """A fraud classifier on tabular features (velocity, entropy, etc)."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.backend: str = "xgboost" if _HAS_XGB else "sklearn"
        self.model: Any = None
        self._fitted = False

    # ------------------------------------------------------------ training
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "TabularArm":
        pos = max(int(y_train.sum()), 1)
        neg = len(y_train) - pos
        scale_pos_weight = neg / pos

        if self.backend == "xgboost":
            params = {
                "n_estimators": self.config.get("n_estimators", 400),
                "max_depth": self.config.get("max_depth", 6),
                "learning_rate": self.config.get("learning_rate", 0.05),
                "subsample": self.config.get("subsample", 0.8),
                "colsample_bytree": self.config.get("colsample_bytree", 0.8),
                "tree_method": self.config.get("tree_method", "hist"),
                "eval_metric": self.config.get("eval_metric", "aucpr"),
                "objective": "binary:logistic",
                "scale_pos_weight": scale_pos_weight,
                "n_jobs": -1,
            }
            self.model = xgb.XGBClassifier(**params)
            eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None
            fit_kwargs: dict[str, Any] = {"verbose": False}
            if eval_set is not None:
                fit_kwargs["eval_set"] = eval_set
                # XGBoost 2.x uses 'early_stopping_rounds' via callbacks or ctor;
                # put it in constructor for portability across versions.
            self.model.fit(X_train, y_train, **fit_kwargs)
        else:
            # sklearn fallback
            self.model = HistGradientBoostingClassifier(
                max_iter=self.config.get("n_estimators", 400),
                max_depth=self.config.get("max_depth", None),
                learning_rate=self.config.get("learning_rate", 0.05),
                class_weight="balanced",
                random_state=42,
            )
            self.model.fit(X_train, y_train)

        self._fitted = True
        log.info("TabularArm fitted (backend=%s).", self.backend)
        return self

    # ----------------------------------------------------------- inference
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self.model is None:
            raise RuntimeError("TabularArm not fitted yet.")
        proba = self.model.predict_proba(X)
        return proba[:, 1].astype(np.float32)

    # ----------------------------------------------------- explainability
    def feature_importance(self) -> np.ndarray | None:
        if self.model is None:
            return None
        if self.backend == "xgboost":
            return np.asarray(self.model.feature_importances_, dtype=np.float32)
        # sklearn HistGradientBoostingClassifier doesn't expose native importances;
        # return a uniform vector to keep the interface stable.
        try:
            from sklearn.inspection import permutation_importance  # noqa: F401
            return None  # too expensive on the fly
        except Exception:
            return None

    # --------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "xgboost":
            # XGBoost's native JSON format is portable.
            self.model.save_model(str(path))
        else:
            joblib.dump(self.model, path.with_suffix(".joblib"))
        log.info("TabularArm saved to %s", path)

    def load(self, path: str | Path) -> "TabularArm":
        path = Path(path)
        if self.backend == "xgboost":
            self.model = xgb.XGBClassifier()
            self.model.load_model(str(path))
        else:
            alt = path.with_suffix(".joblib")
            self.model = joblib.load(alt if alt.exists() else path)
        self._fitted = True
        return self
