"""Response generation with caching."""

from __future__ import annotations

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.cache import get_cached_response, save_response
from src.config import RESPONSE_MAX_TOKENS, RESPONSE_TEMPERATURE
from src.cost_tracker import PairCost
from src.openrouter_client import OpenRouterClient
from src.prompts import build_response_prompt
from src.questions import QUESTIONS, Question


def generate_response(
    client: OpenRouterClient,
    model_id: str,
    question: Question,
    cost_record: PairCost | None = None,
) -> str:
    """Generate a response for a single question, using cache if available.

    Returns the response text.
    """
    # Check cache first
    cached = get_cached_response(model_id, question.id)
    if cached is not None:
        return cached["response"]

    # Generate via API
    messages = build_response_prompt(question)
    result = client.chat(
        model=model_id,
        messages=messages,
        max_tokens=RESPONSE_MAX_TOKENS,
        temperature=RESPONSE_TEMPERATURE,
    )

    # Save to cache
    data = {
        "question_id": question.id,
        "model": model_id,
        "response": result.content,
        "tokens_in": result.usage.prompt_tokens,
        "tokens_out": result.usage.completion_tokens,
        "cost_usd": result.usage.cost_usd,
    }
    save_response(model_id, question.id, data)

    # Track cost
    if cost_record is not None:
        cost_record.add(
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.cost_usd,
        )

    return result.content


def generate_all_responses(
    client: OpenRouterClient,
    model_id: str,
    cost_record: PairCost | None = None,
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
        transient=True,
    ) as progress:
        task = progress.add_task(
            f"Generating responses: {model_id}",
            total=len(QUESTIONS),
        )
        for question in QUESTIONS:
            text = generate_response(client, model_id, question, cost_record)
            responses[question.id] = text
            progress.advance(task)

    return responses
