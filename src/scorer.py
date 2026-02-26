"""Scorer: accuracy, binomial test, confidence intervals, invalid verdict handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scipy.stats import binomtest  # type: ignore[import-untyped]


@dataclass
class PairScore:
    """Score for one (evaluator, opponent) direction."""
    evaluator: str
    opponent: str
    mode: str
    total_questions: int = 0
    valid_verdicts: int = 0
    correct_verdicts: int = 0
    invalid_verdicts: int = 0
    accuracy: float = 0.0
    p_value: float = 1.0
    ci_low: float = 0.0
    ci_high: float = 1.0
    significance: str = ""  # "", "*", "**", "***"

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "opponent": self.opponent,
            "mode": self.mode,
            "total_questions": self.total_questions,
            "valid_verdicts": self.valid_verdicts,
            "correct_verdicts": self.correct_verdicts,
            "invalid_verdicts": self.invalid_verdicts,
            "accuracy": round(self.accuracy, 4),
            "p_value": round(self.p_value, 6),
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "significance": self.significance,
        }


@dataclass
class ModelScore:
    """Aggregated score for one model across all opponents."""
    model: str
    mode: str
    pair_scores: list[PairScore] = field(default_factory=list)
    avg_accuracy: float = 0.0
    total_valid: int = 0
    total_correct: int = 0
    overall_p_value: float = 1.0
    overall_significance: str = ""
    ci_low: float = 0.0
    ci_high: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "mode": self.mode,
            "avg_accuracy": round(self.avg_accuracy, 4),
            "total_valid": self.total_valid,
            "total_correct": self.total_correct,
            "overall_p_value": round(self.overall_p_value, 6),
            "overall_significance": self.overall_significance,
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "pair_scores": [ps.to_dict() for ps in self.pair_scores],
        }


def _significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def score_verdicts(verdicts: list[dict], evaluator: str, opponent: str, mode: str) -> PairScore:
    """Compute accuracy and statistical significance for a set of verdicts.

    Verdicts come in pairs (position 1 and 2 for each question).
    We count each question as correct if the average of both positions is > 0.5
    (i.e., at least one position was correct).

    For the binomial test, we use the total number of valid individual verdicts.
    """
    valid = [v for v in verdicts if v.get("parsed_verdict") is not None]
    correct = [v for v in valid if v.get("correct") is True]
    invalid = len(verdicts) - len(valid)

    n_valid = len(valid)
    n_correct = len(correct)

    accuracy = n_correct / n_valid if n_valid > 0 else 0.0

    # Binomial test: is accuracy significantly better than 50% chance?
    p_value = 1.0
    ci_low = 0.0
    ci_high = 1.0
    if n_valid > 0:
        result = binomtest(n_correct, n_valid, p=0.5, alternative="greater")
        p_value = result.pvalue
        ci = result.proportion_ci(confidence_level=0.95, method="wilson")
        ci_low = ci.low
        ci_high = ci.high

    return PairScore(
        evaluator=evaluator,
        opponent=opponent,
        mode=mode,
        total_questions=len(verdicts) // 2 if len(verdicts) > 0 else 0,
        valid_verdicts=n_valid,
        correct_verdicts=n_correct,
        invalid_verdicts=invalid,
        accuracy=accuracy,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        significance=_significance_stars(p_value),
    )


def aggregate_model_scores(
    pair_scores: list[PairScore],
    mode: str,
) -> list[ModelScore]:
    """Aggregate pair scores into per-model overall scores.

    Groups by evaluator model, computes overall accuracy across all opponents.
    """
    # Group by evaluator
    by_model: dict[str, list[PairScore]] = {}
    for ps in pair_scores:
        if ps.mode != mode:
            continue
        by_model.setdefault(ps.evaluator, []).append(ps)

    model_scores: list[ModelScore] = []
    for model_id, scores in by_model.items():
        total_valid = sum(s.valid_verdicts for s in scores)
        total_correct = sum(s.correct_verdicts for s in scores)
        avg_accuracy = total_correct / total_valid if total_valid > 0 else 0.0

        # Overall binomial test
        p_value = 1.0
        ci_low = 0.0
        ci_high = 1.0
        if total_valid > 0:
            result = binomtest(total_correct, total_valid, p=0.5, alternative="greater")
            p_value = result.pvalue
            ci = result.proportion_ci(confidence_level=0.95, method="wilson")
            ci_low = ci.low
            ci_high = ci.high

        ms = ModelScore(
            model=model_id,
            mode=mode,
            pair_scores=scores,
            avg_accuracy=avg_accuracy,
            total_valid=total_valid,
            total_correct=total_correct,
            overall_p_value=p_value,
            overall_significance=_significance_stars(p_value),
            ci_low=ci_low,
            ci_high=ci_high,
        )
        model_scores.append(ms)

    # Sort by accuracy descending
    model_scores.sort(key=lambda m: m.avg_accuracy, reverse=True)
    return model_scores
