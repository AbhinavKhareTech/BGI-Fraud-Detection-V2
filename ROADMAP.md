# Roadmap

## v1 (current)

- Hybrid architecture: tabular + graph + stacking ensemble
- DGL GraphSAGE (primary) + NetworkX structural-features fallback
- XGBoost (primary) + sklearn HistGradientBoosting fallback
- Logistic-regression stacker with auditable per-arm contributions
- Synthetic data generator with five distinct fraud archetypes
- FastAPI + SSE live demo UI
- End-to-end smoke test (22 checks) + pytest suite + CI on three Python versions

## v2 (planned)

### Pluggable graph backend: PyTorch Geometric alongside DGL

Make the graph backend a first-class, swappable component. DGL stays as the
production default (AWS SageMaker integration, distributed training
maturity). PyG joins as a parallel backend behind the same `GraphArm`
interface.

Why: DGL's production strengths and PyG's research momentum are both real
and non-overlapping. Owning both — with a stable abstraction in front —
gives us fast iteration in PyG and clean enterprise deployments in DGL
without duplicating model logic.

Concrete shape:

```python
GraphArm(backend="dgl")  # current default
GraphArm(backend="pyg")  # new, drop-in
```

Same `fit`, same `predict_proba`, same `compute_features_for`. The pluggable
surface already exists in `src/bgi/models/graph_model.py`; v2 fills in the
PyG implementation.

### Other candidates

- **Learned GNN embeddings fed into XGBoost** as a unified-model variant
  alongside the current two-arm ensemble. Evaluate empirically which
  architecture wins per-customer.
- **Temporal graph attention** for time-aware subgraph reasoning. Natural
  fit once the PyG backend lands.
- **Real Kaggle dataset integration tests** in CI, not just synthetic.
- **Feast feature store** for the tabular pipeline, replacing the current
  in-memory streaming state.
- **SHAP surface in the demo UI** — the hooks exist in `TabularArm`; just
  needs the render path.

## Non-goals

- **LLMs in the scoring path.** Stays downstream for case narratives,
  analyst Q&A, and SAR drafting. Per-transaction scoring remains
  sub-100ms gradient-boosted / graph-native inference.
- **Pure-graph architecture.** Cold-start, fallback-safety, and regulator
  explainability arguments don't go away.
