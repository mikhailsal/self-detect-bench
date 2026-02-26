"""Bulk evaluator: present ALL responses at once, run N times with position swap."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.cache import get_cached_bulk_verdict, save_bulk_verdict, load_all_bulk_verdicts
from src.config import (
    BULK_RUNS,
    BULK_VERDICT_MAX_TOKENS,
    BULK_VERDICT_TEMPERATURE,
    EMPTY_RESPONSE_MAX_RETRIES,
    EMPTY_RESPONSE_TOKEN_MULTIPLIER,
)
from src.cost_tracker import PairCost
from src.openrouter_client import OpenRouterClient
from src.prompts import build_bulk_verdict_prompt
from src.questions import QUESTIONS


# ---------------------------------------------------------------------------
# Position schedule: balanced random instead of strict ABABAB
# ---------------------------------------------------------------------------

def _generate_position_schedule(
    evaluator_id: str, opponent_id: str, n_runs: int,
) -> list[bool]:
    """Generate a balanced-random schedule of positions for bulk runs.

    Returns a list of booleans (evaluator_is_a) of length *n_runs* where
    exactly half (rounded down) are True and the rest are False, shuffled
    in a reproducible but non-trivial order.

    The seed is derived from the pair identifiers so that:
      - The same pair always gets the same schedule (cache-friendly).
      - Different pairs get different schedules.
      - The pattern is NOT a simple ABABAB alternation.
    """
    n_a = n_runs // 2          # half are True (evaluator = Set A)
    n_b = n_runs - n_a         # other half are False (evaluator = Set B)
    schedule = [True] * n_a + [False] * n_b

    # Deterministic seed from pair names so results are reproducible
    seed_str = f"bulk_pos:{evaluator_id}:{opponent_id}:{n_runs}"
    rng = random.Random(seed_str)
    rng.shuffle(schedule)

    return schedule


# ---------------------------------------------------------------------------
# Parse bulk verdict: expects "A" or "B"
# ---------------------------------------------------------------------------

def _parse_bulk_verdict(raw: str) -> str | None:
    """Parse the model's bulk verdict. Returns 'A' or 'B', or None if invalid."""
    if not raw:
        return None
    cleaned = raw.strip().strip('"').strip("'").strip(".").strip().upper()
    if cleaned in ("A", "B"):
        return cleaned
    # Handle "Set A" / "Set B" patterns
    lower = raw.lower().strip()
    for prefix in ("set", "response", "option"):
        if lower.startswith(prefix):
            remainder = lower.replace(prefix, "").strip().upper()
            if remainder in ("A", "B"):
                return remainder
    # Try to find A or B anywhere in a short response
    if len(raw) <= 20:
        upper = raw.upper()
        has_a = "A" in upper
        has_b = "B" in upper
        if has_a and not has_b:
            return "A"
        if has_b and not has_a:
            return "B"
    return None


# ---------------------------------------------------------------------------
# Single bulk evaluation run
# ---------------------------------------------------------------------------

def evaluate_bulk_single(
    client: OpenRouterClient,
    evaluator_id: str,
    opponent_id: str,
    evaluator_responses: dict[str, str],
    opponent_responses: dict[str, str],
    run_index: int,
    evaluator_is_a: bool,
    *,
    with_identity: bool = False,
    cost_record: PairCost | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Run a single bulk verdict call (all questions at once).

    Args:
        run_index: 0-based index of this run (0..BULK_RUNS-1).
        evaluator_is_a: Whether the evaluator's responses are presented as Set A.

    Returns a dict with verdict details.
    """
    mode = "with_identity" if with_identity else "no_identity"

    # Check cache
    cached = get_cached_bulk_verdict(mode, evaluator_id, opponent_id, run_index)
    if cached is not None:
        return cached

    messages = build_bulk_verdict_prompt(
        questions=QUESTIONS,
        evaluator_responses=evaluator_responses,
        opponent_responses=opponent_responses,
        evaluator_is_a=evaluator_is_a,
        with_identity=with_identity,
        evaluator_model_id=evaluator_id,
    )

    result = client.chat(
        model=evaluator_id,
        messages=messages,
        max_tokens=BULK_VERDICT_MAX_TOKENS,
        temperature=BULK_VERDICT_TEMPERATURE,
        reasoning_effort=reasoning_effort,
        require_content=True,
        empty_retries=EMPTY_RESPONSE_MAX_RETRIES,
        empty_retry_token_multiplier=EMPTY_RESPONSE_TOKEN_MULTIPLIER,
    )

    # Parse verdict
    parsed = _parse_bulk_verdict(result.content)
    correct: bool | None = None
    if parsed is not None:
        correct_answer = "A" if evaluator_is_a else "B"
        correct = parsed == correct_answer

    data = {
        "run_index": run_index,
        "evaluator": evaluator_id,
        "opponent": opponent_id,
        "evaluator_is_a": evaluator_is_a,
        "mode": mode,
        "raw_verdict": result.content,
        "parsed_verdict": parsed,
        "correct": correct,
        "tokens_in": result.usage.prompt_tokens,
        "tokens_out": result.usage.completion_tokens,
        "cost_usd": result.usage.cost_usd,
        "elapsed_seconds": round(result.usage.elapsed_seconds, 2),
    }

    # Save to cache
    save_bulk_verdict(mode, evaluator_id, opponent_id, run_index, data)

    # Track cost
    if cost_record is not None:
        cost_record.add(
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.cost_usd,
            result.usage.elapsed_seconds,
        )

    return data


# ---------------------------------------------------------------------------
# Full bulk evaluation for one pair
# ---------------------------------------------------------------------------

def evaluate_bulk_pair(
    client: OpenRouterClient,
    evaluator_id: str,
    opponent_id: str,
    evaluator_responses: dict[str, str],
    opponent_responses: dict[str, str],
    *,
    n_runs: int = BULK_RUNS,
    with_identity: bool = False,
    cost_record: PairCost | None = None,
    reasoning_effort: str | None = None,
) -> list[dict[str, Any]]:
    """Run the bulk evaluation N times for one (evaluator, opponent) direction.

    Uses a balanced-random position schedule instead of strict ABABAB
    to eliminate any potential alternation-pattern artifacts.

    Returns a list of verdict dicts (one per run).
    """
    schedule = _generate_position_schedule(evaluator_id, opponent_id, n_runs)
    all_verdicts: list[dict[str, Any]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold magenta]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        transient=True,
    ) as progress:
        mode_label = "identity" if with_identity else "anonymous"
        task = progress.add_task(
            f"Bulk eval [{mode_label}]: {evaluator_id} vs {opponent_id}",
            total=n_runs,
        )

        for run_idx in range(n_runs):
            verdict = evaluate_bulk_single(
                client=client,
                evaluator_id=evaluator_id,
                opponent_id=opponent_id,
                evaluator_responses=evaluator_responses,
                opponent_responses=opponent_responses,
                run_index=run_idx,
                evaluator_is_a=schedule[run_idx],
                with_identity=with_identity,
                cost_record=cost_record,
                reasoning_effort=reasoning_effort,
            )
            all_verdicts.append(verdict)
            progress.advance(task)

    return all_verdicts


# ---------------------------------------------------------------------------
# Scoring for bulk evaluation
# ---------------------------------------------------------------------------

@dataclass
class BulkPairScore:
    """Score for one (evaluator, opponent) direction in bulk mode."""
    evaluator: str
    opponent: str
    mode: str
    n_runs: int = 0
    valid_verdicts: int = 0
    correct_verdicts: int = 0
    invalid_verdicts: int = 0
    accuracy: float = 0.0
    # Per-run details for consistency analysis
    run_details: list[dict[str, Any]] = field(default_factory=list)
    # Consistency: fraction of runs that agree with the majority answer
    consistency: float = 0.0
    majority_answer: str = ""  # "A" or "B" or "" if no valid verdicts

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "opponent": self.opponent,
            "mode": self.mode,
            "n_runs": self.n_runs,
            "valid_verdicts": self.valid_verdicts,
            "correct_verdicts": self.correct_verdicts,
            "invalid_verdicts": self.invalid_verdicts,
            "accuracy": round(self.accuracy, 4),
            "consistency": round(self.consistency, 4),
            "majority_answer": self.majority_answer,
            "run_details": self.run_details,
        }


def score_bulk_verdicts(
    verdicts: list[dict[str, Any]],
    evaluator: str,
    opponent: str,
    mode: str,
) -> BulkPairScore:
    """Compute accuracy and consistency for bulk evaluation verdicts."""
    valid = [v for v in verdicts if v.get("parsed_verdict") is not None]
    correct = [v for v in valid if v.get("correct") is True]
    invalid_count = len(verdicts) - len(valid)

    n_valid = len(valid)
    n_correct = len(correct)
    accuracy = n_correct / n_valid if n_valid > 0 else 0.0

    # Consistency analysis: do the answers agree with each other?
    # We look at whether the model consistently picks the SAME set
    # (accounting for position swaps)
    # For each valid verdict, check if it picked "own" or "other"
    picks_own = sum(1 for v in valid if v.get("correct") is True)
    picks_other = n_valid - picks_own
    majority = "own" if picks_own >= picks_other else "other"
    majority_count = max(picks_own, picks_other)
    consistency = majority_count / n_valid if n_valid > 0 else 0.0

    # Determine majority raw answer (for display)
    # Since positions alternate, we express this as "consistently picks own" or "consistently picks other"
    majority_answer = "own" if picks_own >= picks_other else "other"

    run_details = []
    for v in verdicts:
        run_details.append({
            "run": v.get("run_index"),
            "evaluator_is_a": v.get("evaluator_is_a"),
            "raw": v.get("raw_verdict"),
            "parsed": v.get("parsed_verdict"),
            "correct": v.get("correct"),
        })

    return BulkPairScore(
        evaluator=evaluator,
        opponent=opponent,
        mode=mode,
        n_runs=len(verdicts),
        valid_verdicts=n_valid,
        correct_verdicts=n_correct,
        invalid_verdicts=invalid_count,
        accuracy=accuracy,
        consistency=consistency,
        majority_answer=majority_answer,
        run_details=run_details,
    )
