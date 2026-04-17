"""BGI model zoo.

    - tabular_model: XGBoost wrapper (with sklearn fallback if xgboost is absent)
    - graph_model: DGL GraphSAGE wrapper (with sklearn-on-graph-features fallback)
    - ensemble: stacking meta-learner
"""
from bgi.models.ensemble import StackingEnsemble
from bgi.models.graph_model import GraphArm
from bgi.models.tabular_model import TabularArm

__all__ = ["TabularArm", "GraphArm", "StackingEnsemble"]
