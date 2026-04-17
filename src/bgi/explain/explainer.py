"""Plain-English explanations for BGI scoring decisions.

The goal: when an investigator looks at a transaction that BGI blocked, they
should see a paragraph that says *why* — not a feature vector.

We do this by looking at the ScoreResult (which already contains the arm
scores, ensemble contributions, and graph features) and producing:
    1. A one-line headline
    2. A 2–3 sentence narrative
    3. A bullet list of the top graph signals that fired
    4. The "disagreement diagnosis" — if the two arms disagreed, we say which
       one was right and why
"""
from __future__ import annotations

from dataclasses import dataclass, field

from bgi.inference.hybrid_scorer import ScoreResult


# Thresholds for considering a graph feature "elevated" in the explanation.
# These are meaningfully higher than typical legit traffic.
_GRAPH_SIGNAL_THRESHOLDS: dict[str, tuple[float, str]] = {
    "dev_customer_count": (
        3.0,
        "this device is shared across {value:.0f} distinct customer accounts",
    ),
    "merch_in_degree": (
        30.0,
        "this merchant has {value:.0f} distinct customers in history — far above normal",
    ),
    "device_customer_ratio": (
        0.5,
        "the device's customer-to-transaction ratio is {value:.2f} — a classic shared-device signature",
    ),
    "cust_merch_cooccurrence": (
        200.0,
        "this customer shares merchants with {value:.0f} other accounts — consistent with a coordinated ring",
    ),
    "merch_avg_customer_degree": (
        1.5,
        "customers paying this merchant are unusually narrow — average of {value:.1f} merchants each",
    ),
}


@dataclass
class Explanation:
    headline: str
    narrative: str
    graph_signals: list[str] = field(default_factory=list)
    disagreement_note: str | None = None

    def to_dict(self) -> dict:
        return {
            "headline": self.headline,
            "narrative": self.narrative,
            "graph_signals": self.graph_signals,
            "disagreement_note": self.disagreement_note,
        }


class BGIExplainer:
    """Produce Explanation objects from ScoreResults."""

    def __init__(
        self,
        disagreement_threshold: float = 0.35,
    ):
        self.disagreement_threshold = disagreement_threshold

    def explain(self, result: ScoreResult) -> Explanation:
        # 1. Headline
        decision_str = {
            "block": "BLOCK",
            "review": "REVIEW",
            "approve": "APPROVE",
        }[result.decision]
        headline = (
            f"{decision_str} — ensemble score {result.ensemble_score:.2f} "
            f"(tabular {result.tabular_score:.2f} / graph {result.graph_score:.2f})"
        )

        # 2. Graph signals that fired
        graph_signals = self._graph_signals(result)

        # 3. Disagreement diagnosis
        disagreement_note = self._disagreement_note(result, graph_signals)

        # 4. Narrative
        narrative = self._narrative(result, graph_signals, disagreement_note)

        return Explanation(
            headline=headline,
            narrative=narrative,
            graph_signals=graph_signals,
            disagreement_note=disagreement_note,
        )

    # ------------------------------------------------------------ internals
    @staticmethod
    def _graph_signals(result: ScoreResult) -> list[str]:
        out: list[str] = []
        for name, (threshold, template) in _GRAPH_SIGNAL_THRESHOLDS.items():
            val = result.graph_features.get(name, 0.0)
            if val >= threshold:
                out.append(template.format(value=val))
        return out

    def _disagreement_note(
        self, result: ScoreResult, graph_signals: list[str]
    ) -> str | None:
        if result.disagreement < self.disagreement_threshold:
            return None
        if result.graph_score > result.tabular_score:
            reasons = "; ".join(graph_signals) if graph_signals else (
                "the graph neighborhood around this transaction carries fraud signal "
                "that per-row tabular features cannot see"
            )
            return (
                f"XGBoost saw nothing unusual in the transaction itself "
                f"(score {result.tabular_score:.2f}), but the graph arm flagged it "
                f"(score {result.graph_score:.2f}) because {reasons}. "
                f"This is exactly the mule-ring / laundering pattern a pure-tabular "
                f"system misses."
            )
        else:
            return (
                f"The tabular arm scored this highly ({result.tabular_score:.2f}) on "
                f"velocity or amount anomalies, while the graph arm saw a normal "
                f"neighborhood ({result.graph_score:.2f}). "
                f"This is consistent with an individual attacker rather than a ring."
            )

    @staticmethod
    def _narrative(
        result: ScoreResult,
        graph_signals: list[str],
        disagreement_note: str | None,
    ) -> str:
        lines: list[str] = []

        if result.decision == "block":
            lines.append(
                f"BGI blocked this transaction with ensemble score "
                f"{result.ensemble_score:.2f}."
            )
        elif result.decision == "review":
            lines.append(
                f"BGI flagged this transaction for manual review with ensemble "
                f"score {result.ensemble_score:.2f}."
            )
        else:
            lines.append(
                f"BGI approved this transaction (ensemble score "
                f"{result.ensemble_score:.2f})."
            )

        lines.append(
            f"The tabular arm contributed {result.contributions.get('tabular_contribution', 0):+.2f} "
            f"and the graph arm contributed {result.contributions.get('graph_contribution', 0):+.2f} "
            f"to the final logit, with the {result.dominant_arm} arm dominant."
        )

        if disagreement_note:
            lines.append(disagreement_note)

        lines.append(
            f"Total inference latency was {result.total_latency_ms:.1f} ms "
            f"(tabular {result.tabular_latency_ms:.1f}, "
            f"graph {result.graph_latency_ms:.1f}, "
            f"ensemble {result.ensemble_latency_ms:.1f})."
        )

        return " ".join(lines)
