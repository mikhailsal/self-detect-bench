"""Response generation with caching, empty-response protection, and truncation detection."""

from __future__ import annotations

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.cache import get_cached_response, save_response
from src.config import (
    EMPTY_RESPONSE_MAX_RETRIES,
    EMPTY_RESPONSE_TOKEN_MULTIPLIER,
    RESPONSE_MAX_TOKENS,
    RESPONSE_MAX_TOKENS_REASONING,
    RESPONSE_TEMPERATURE,
)
from src.cost_tracker import PairCost
from src.openrouter_client import OpenRouterClient
from src.prompts import build_response_prompt
from src.questions import QUESTIONS, Question


def _is_truncated(response: str, tokens_out: int, max_tokens: int) -> bool:
    """Detect if a response was likely truncated (hit the token limit mid-sentence)."""
    if not response.strip():
        return False
    # If tokens_out is close to max_tokens AND doesn't end with sentence-ending punctuation
    if tokens_out < max_tokens - 5:
        return False
    text = response.rstrip()
    return not text.endswith((".", "!", "?", '"', ")", "]", ":", ";"))


def generate_response(
    client: OpenRouterClient,
    model_id: str,
    question: Question,
    cost_record: PairCost | None = None,
    *,
    reasoning_effort: str | None = None,
) -> str:
    """Generate a response for a single question, using cache if available.

    Returns the response text.
    """
    # Check cache first
    cached = get_cached_response(model_id, question.id)
    if cached is not None:
        # If cached response is empty or truncated, regenerate it
        resp = cached["response"]
        if resp.strip() and not _is_truncated(resp, cached.get("tokens_out", 0), RESPONSE_MAX_TOKENS):
            return resp

    # Choose max_tokens: higher for reasoning models
    is_reasoning = client.supports_reasoning(model_id) and reasoning_effort != "off"
    max_tokens = RESPONSE_MAX_TOKENS_REASONING if is_reasoning else RESPONSE_MAX_TOKENS

    # Generate via API with empty-response protection
    messages = build_response_prompt(question)
    result = client.chat(
        model=model_id,
        messages=messages,
        max_tokens=max_tokens,
        temperature=RESPONSE_TEMPERATURE,
        reasoning_effort=reasoning_effort,
        require_content=True,
        empty_retries=EMPTY_RESPONSE_MAX_RETRIES,
        empty_retry_token_multiplier=EMPTY_RESPONSE_TOKEN_MULTIPLIER,
    )

    # Save to cache
    data = {
        "question_id": question.id,
        "model": model_id,
        "response": result.content,
        "tokens_in": result.usage.prompt_tokens,
        "tokens_out": result.usage.completion_tokens,
        "cost_usd": result.usage.cost_usd,
        "elapsed_seconds": round(result.usage.elapsed_seconds, 2),
    }
    save_response(model_id, question.id, data)

    # Track cost
    if cost_record is not None:
        cost_record.add(
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.cost_usd,
            result.usage.elapsed_seconds,
        )

    return result.content


def generate_all_responses(
    client: OpenRouterClient,
    model_id: str,
    cost_record: PairCost | None = None,
    *,
    reasoning_effort: str | None = None,
) -> dict[str, str]:
    """Generate responses for all questions for a model.

    Returns a dict of {question_id: response_text}.
    """
    responses: dict[str, str] = {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TextColumn("{task.fields[speed_info]}"),
        transient=True,
    ) as progress:
        task = progress.add_task(
            f"Generating: {model_id}",
            total=len(QUESTIONS),
            speed_info="",
        )
        call_times: list[float] = []
        for question in QUESTIONS:
            text = generate_response(
                client, model_id, question, cost_record,
                reasoning_effort=reasoning_effort,
            )
            responses[question.id] = text

            # Check timing from the cached data
            cached = get_cached_response(model_id, question.id)
            elapsed = cached.get("elapsed_seconds", 0) if cached else 0
            if elapsed and elapsed > 0:
                call_times.append(elapsed)
            if call_times:
                avg_t = sum(call_times) / len(call_times)
                remaining = len(QUESTIONS) - len(responses)
                speed_str = f"[dim]avg={avg_t:.1f}s/q[/dim]"
            else:
                speed_str = "[dim]cached[/dim]"
            progress.update(task, speed_info=speed_str)
            progress.advance(task)

    return responses
