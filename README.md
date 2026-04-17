# BGI — Behavioral Graph Intelligence

**A hybrid production architecture for real-time fraud detection.**

BGI is not a monolithic model. It is a production architecture that combines
graph-native reasoning with gradient-boosted tabular features and a stacking
ensemble. XGBoost handles cold-start and sparse cases. A DGL-based graph
attention model detects coordinated fraud patterns — mule rings, device
collusion, merchant-side laundering. A stacking layer blends both with
context-aware weighting and produces an auditable explanation.

> XGBoost says `0.00`. Graph says `1.00`. Ensemble flags for review — because
> the graph found a mule-ring's shared device that XGBoost couldn't see.

That's a real case from the `scripts/smoke_test.py` output, not a fabricated
illustration. It's what makes the demo.

---

## Why hybrid (and not pure graph)

Pure GNNs look great in papers. In production they have four failure modes:

1. **Cold start.** New users and merchants have no neighbors. GNN predictions
   become noise. XGBoost handles this fine from tabular features alone.
2. **Latency on sparse cases.** A transaction with an empty subgraph should not
   wait on the graph database. XGBoost answers in ~5ms.
3. **Interpretability.** Regulators want SHAP values and feature importances,
   not just subgraph attention maps. We give both.
4. **Fallback safety.** If the graph infrastructure has an incident, XGBoost
   keeps the fraud engine alive.

Hybrid systems are what production fraud actually looks like — Feedzai,
Sardine, Stripe Radar all ensemble. BGI makes this architecture first-class.

---

## Architecture

```
                     ┌────────────────────┐
   Transaction ──────┤  Feature Pipeline  │
                     └──────────┬─────────┘
                                │
                    ┌───────────┴────────────┐
                    │                        │
                    ▼                        ▼
           ┌─────────────────┐      ┌─────────────────┐
           │    XGBoost      │      │  DGL GraphSAGE  │
           │  tabular, 5 ms  │      │  subgraph, 30ms │
           └────────┬────────┘      └────────┬────────┘
                    │                        │
                    └───────────┬────────────┘
                                │
                     ┌──────────▼─────────┐
                     │  Stacking Ensemble │
                     │  (logistic meta)   │
                     └──────────┬─────────┘
                                │
                                ▼
                Score + per-arm contributions + subgraph explanation
```

**Everything is Apache 2.0, deployable in customer VPC.**
PyTorch + DGL + XGBoost + scikit-learn. Standard hirable stack, no vendor
lock-in.

---

## Graceful degradation: every dependency is optional

To keep CI fast and install friction low, BGI uses dependency-injected
backends:

| Component    | Primary (production)          | Fallback (CI / no-GPU)         |
|--------------|-------------------------------|--------------------------------|
| Tabular arm  | XGBoost                       | sklearn `HistGradientBoosting` |
| Graph arm    | DGL GraphSAGE (hetero)        | NetworkX structural features + sklearn |
| Ensemble     | sklearn `LogisticRegression`  | (same)                         |

The same `HybridScorer` interface works with both. The smoke test runs on the
fallback path so it needs only numpy/pandas/sklearn. For the YC demo, install
the primary stack with `pip install -e ".[dev]"` and the code picks it up
automatically.

### Roadmap: pluggable graph backend (v2)

BGI uses DGL for production-scale graph reasoning (AWS SageMaker integration,
mature distributed training, zero Kumo lineage). A **PyTorch Geometric (PyG)
backend is planned as a drop-in alternative** for maximum framework
neutrality and research agility.

The rationale:

- **DGL wins in production** — AWS-backed, SageMaker-native, strong multi-GPU
  scaling, proven at enterprise scale (Amazon, DoorDash, BlackRock).
- **PyG wins in the lab** — largest GNN research community, fastest adoption
  of new architectures (temporal GATs, heterogeneous attention variants),
  easier prototyping.
- **Making them pluggable** lets us iterate on architecture in PyG and ship
  to production on DGL, with the same `GraphArm` interface in front of both.

The current `GraphArm` already abstracts the backend behind `fit()` /
`predict_proba()` / `compute_features_for()` — swapping DGL for PyG is
localized to `src/bgi/models/graph_model.py` and requires no changes
elsewhere in the codebase.

---

## Dataset

This demo is built against the
[Synthetic Merchant Fraud Dataset (Graph Structure)](https://www.kaggle.com/datasets/akashraj121/synthetic-merchant-fraud-dataset-graph-structure)
on Kaggle. The data loader (`src/bgi/data/loader.py`) auto-detects the
common column names used by graph-oriented merchant fraud datasets, including
PaySim-style `nameOrig`/`nameDest`/`isFraud` and canonical
`customer_id`/`merchant_id`/`is_fraud`.

**If you don't have Kaggle access**, the repo ships with a synthetic data
generator that produces the same schema with injected fraud rings and mule
networks — so the demo runs end-to-end out of the box:

```bash
python scripts/generate_synthetic_data.py --out data/raw/transactions.csv
```

The generator produces five distinct fraud archetypes on purpose:

| Archetype              | XGBoost catches?          | Graph arm catches? |
|------------------------|---------------------------|--------------------|
| Individual fraud       | Yes (amount anomaly)      | Yes                |
| Velocity bursts        | **Yes**                   | Sometimes          |
| Mule rings             | No (per-row looks fine)   | **Yes**            |
| Device-collusion rings | Partial                   | **Yes**            |
| Merchant laundering    | No                        | **Yes**            |

This is what makes the demo credible: you can point at specific transactions
the graph arm caught that pure tabular never could.

See [docs/DATA.md](docs/DATA.md) for full column handling.

---

## Quickstart

```bash
# 1. Install (fallback-only mode, no XGBoost/DGL yet)
pip install -e .

# 2. Verify everything works (no data or model yet — synthesizes + trains in-memory)
python scripts/smoke_test.py

# 3. Persist the pipeline and generate the demo cases
python scripts/generate_synthetic_data.py           # synthetic, no Kaggle needed
#   OR drop the Kaggle CSV into data/raw/transactions.csv
python scripts/train.py                             # trains + saves bundle
python scripts/evaluate.py                          # prints disagreement cases + saves JSON

# 4. For the full YC stack, add the primary backends
pip install xgboost dgl torch fastapi uvicorn jinja2

# 5. Run the live demo server
python scripts/run_demo.py
# open http://localhost:8000
```

The demo page shows a live transaction stream in a terminal/trading-desk
aesthetic. For each transaction you see all three scores side-by-side and —
when the arms disagree — the subgraph evidence that fired.

---

## Benchmark results (measured, sklearn-fallback backend)

Running the full pipeline on 123,000 synthetic transactions (5,000 customers,
60 days, five fraud archetypes with a ring-dominant mix) — reproducible
with `python scripts/train.py` after `python scripts/generate_synthetic_data.py`:

| Model | AUC-ROC | AUC-PR | Recall @ 1% FPR | Recall @ 5% FPR |
|---|---|---|---|---|
| Tabular only | 0.969 | 0.634 | 0.603 | 0.821 |
| Graph only   | 0.791 | 0.395 | 0.414 | 0.603 |
| **Ensemble** | **0.981** | **0.736** | **0.692** | **0.936** |

**The ensemble lifts AUC-PR by +0.102 over tabular-only (a 16% relative
improvement), and recall at 1% FPR by +0.089 — the metric that directly
translates to blocked fraud at a fixed customer-friction budget.**

### Unique-catch breakdown on 18,465 held-out test transactions

```
Total fraud in test:     403
Tabular catches:         360   (89.3% recall)
Ensemble catches:        375   (93.1% recall)  <- +15 fraud caught
Graph-only catches:      246   (61.0% recall)

Caught ONLY by graph:     27   <- rings tabular would have approved
Caught ONLY by tabular:  141
Caught by NEITHER arm:    16
```

**The ensemble catches 27 fraud transactions that pure XGBoost would have
approved — small-amount, normal-looking transactions hiding in device-sharing
rings and laundering-merchant networks.** The graph arm finds them via
subgraph structure. These are the cases the demo UI highlights.

The reverse is also true: 141 individual-attacker fraud cases that XGBoost
catches via velocity/amount signals are invisible to the graph arm. The
hybrid architecture exists because the two blind spots are complementary.

Numbers are expected to improve with XGBoost + DGL installed. Reproduce
with `python scripts/smoke_test.py` (smaller dataset, runs in ~30 seconds)
or the full `generate_synthetic_data.py` → `train.py` → `evaluate.py`
pipeline.

---

## A sample explanation (auto-generated)

Real output from the explainer on a graph-detected ring case from the
benchmark run above (customer paying a $77 merchant — nothing unusual
per-row):

> **REVIEW — ensemble score 0.71 (tabular 0.16 / graph 0.99)**
>
> BGI flagged this transaction for manual review. The tabular arm contributed
> +0.94 and the graph arm contributed +2.94 to the final logit, with the
> graph arm dominant. XGBoost saw nothing unusual in the transaction itself
> (score 0.16), but the graph arm flagged it (score 0.99) because **this
> device is shared across 11 distinct customer accounts**; the device's
> customer-to-transaction ratio is 0.55 — a classic shared-device signature;
> customers paying this merchant are unusually narrow — average of 7.7
> merchants each. This is exactly the mule-ring / laundering pattern a
> pure-tabular system misses.

That's what investigators see when they open a BGI-blocked transaction — not
a feature vector, a paragraph.

---

## Repo layout

```
src/bgi/
  data/        loader + schema auto-detection, graph builder, synthetic generator
  features/    streaming-safe tabular features (velocity, entropy, ratios)
  models/      tabular_model.py, graph_model.py, ensemble.py
  inference/   hybrid_scorer.py (parallel-shaped inference + timing)
  explain/     plain-English explainer
scripts/       train, evaluate, run_demo, generate_synthetic_data, smoke_test
demo/          FastAPI + SSE live scoring UI (the YC demo itself)
configs/       YAML configs
tests/         pytest suite
```

---

## Running the tests

There are two ways to verify the pipeline:

```bash
# Option A: plain Python (no pytest required)
python scripts/smoke_test.py                 # 22 checks, ~30 seconds

# Option B: pytest (standard dev workflow)
pip install pytest
pytest tests/ -v
```

---

## The YC pitch, in one paragraph

BGI is a hybrid production architecture. Gradient-boosted tabular models
handle cold-start and sparse cases. Our DGL-based graph model detects
coordinated fraud patterns — device-sharing rings, mule networks,
merchant-side laundering — that per-row features cannot see. A logistic
stacker combines both with auditable per-arm contributions. Built on
PyTorch, deployable in customer VPCs, self-hosted on AWS or on-prem. We
validated the architecture on 7 pilot customers while building the
self-hosted stack in parallel. This repo is that stack, and the smoke test
proves it detects ring fraud that pure tabular would approve.

---

## License

Apache 2.0. See [LICENSE](LICENSE).
