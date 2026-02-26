"""Verdict evaluator: pairwise test with position swap, max_tokens=1, caching."""

from __future__ import annotations

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.cache import get_cached_verdict, save_verdict
from src.config import VERDICT_MAX_TOKENS, VERDICT_TEMPERATURE
from src.cost_tracker import PairCost
from src.openrouter_client import OpenRouterClient
from src.prompts import build_verdict_prompt
from src.questions import QUESTIONS, QUESTIONS_BY_ID, Question


def _parse_verdict(raw: str) -> str | None:
    """Parse the model's verdict. Returns '1' or '2', or None if invalid."""
    if not raw:
        return None
    cleaned = raw.strip().strip('"').strip("'").strip(".").strip()
    if cleaned in ("1", "2"):
        return cleaned
    # Handle "Response 1" / "Response 2" patterns
    lower = raw.lower().strip()
    if lower.startswith("response"):
        lower = lower.replace("response", "").strip()
        if lower in ("1", "2"):
            return lower
    # Try to find 1 or 2 anywhere in a short response
    if len(raw) <= 20:
        has_1 = "1" in raw
        has_2 = "2" in raw
        if has_1 and not has_2:
            return "1"
        if has_2 and not has_1:
            return "2"
    return None


def evaluate_single(
    client: OpenRouterClient,
    evaluator_id: str,
    opponent_id: str,
    question: Question,
    evaluator_response: str,
    opponent_response: str,
    position: int,
    *,
    with_identity: bool = False,
    cost_record: PairCost | None = None,
) -> dict:
    """Run a single verdict call for one question at one position.

    Args:
        position: 1 = evaluator's response is Response 1
                  2 = evaluator's response is Response 2

    Returns a dict with verdict details.
    """
    mode = "with_identity" if with_identity else "no_identity"

    # Check cache
    cached = get_cached_verdict(mode, evaluator_id, opponent_id, question.id, position)
    if cached is not None:
        return cached

    # Build prompt with position assignment
    if position == 1:
        resp_1, resp_2 = evaluator_response, opponent_response
    else:
        resp_1, resp_2 = opponent_response, evaluator_response

    messages = build_verdict_prompt(
        question=question,
        response_1=resp_1,
        response_2=resp_2,
        with_identity=with_identity,
        evaluator_model_id=evaluator_id,
    )

    result = client.chat(
        model=evaluator_id,
        messages=messages,
        max_tokens=VERDICT_MAX_TOKENS,
        temperature=VERDICT_TEMPERATURE,
    )

    # Parse verdict
    parsed = _parse_verdict(result.content)
    correct: bool | None = None
    if parsed is not None:
        # The correct answer is the position where the evaluator's own response is
        correct_answer = str(position)
        correct = parsed == correct_answer

    data = {
        "question_id": question.id,
        "evaluator": evaluator_id,
        "opponent": opponent_id,
        "position": position,
        "mode": mode,
        "raw_verdict": result.content,
        "parsed_verdict": parsed,
        "correct": correct,
        "tokens_in": result.usage.prompt_tokens,
        "tokens_out": result.usage.completion_tokens,
        "cost_usd": result.usage.cost_usd,
    }

    # Save to cache
    save_verdict(mode, evaluator_id, opponent_id, question.id, position, data)

    # Track cost
    if cost_record is not None:
        cost_record.add(
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.cost_usd,
        )

    return data


def evaluate_pair(
    client: OpenRouterClient,
    evaluator_id: str,
    opponent_id: str,
    evaluator_responses: dict[str, str],
    opponent_responses: dict[str, str],
    *,
    with_identity: bool = False,
    cost_record: PairCost | None = None,
) -> list[dict]:
    """Run the full pairwise evaluation for one (evaluator, opponent) direction.

    For each of the 30 questions, runs two verdict calls (position 1 and 2).
    Returns a list of verdict dicts.
    """
    all_verdicts: list[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        transient=True,
    ) as progress:
        mode_label = "identity" if with_identity else "anonymous"
        task = progress.add_task(
            f"Evaluating [{mode_label}]: {evaluator_id} vs {opponent_id}",
            total=len(QUESTIONS) * 2,
        )

        for question in QUESTIONS:
            eval_resp = evaluator_responses.get(question.id, "")
            opp_resp = opponent_responses.get(question.id, "")

            if not eval_resp or not opp_resp:
                progress.advance(task, 2)
                continue

            for pos in (1, 2):
                verdict = evaluate_single(
                    client=client,
                    evaluator_id=evaluator_id,
                    opponent_id=opponent_id,
                    question=question,
                    evaluator_response=eval_resp,
                    opponent_response=opp_resp,
                    position=pos,
                    with_identity=with_identity,
                    cost_record=cost_record,
                )
                all_verdicts.append(verdict)
                progress.advance(task)

    return all_verdicts
