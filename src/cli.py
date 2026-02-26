"""CLI: run, generate, leaderboard, estimate-cost, clear-cache commands."""

from __future__ import annotations

import sys
from itertools import permutations

import click
from rich.console import Console

from src.cache import (
    clear_all_cache,
    clear_verdicts_only,
    list_cached_verdict_pairs,
    load_all_verdicts,
)
from src.config import AppConfig, load_api_key
from src.cost_tracker import SessionCost, load_lifetime_cost, save_session_to_cost_log
from src.evaluator import evaluate_pair
from src.generator import generate_all_responses
from src.leaderboard import (
    display_cost_estimate,
    display_leaderboard,
    export_results_json,
)
from src.openrouter_client import OpenRouterClient
from src.scorer import PairScore, aggregate_model_scores, score_verdicts

console = Console()


def _parse_models(models_str: str) -> list[str]:
    """Parse comma-separated model IDs."""
    return [m.strip() for m in models_str.split(",") if m.strip()]


def _validate_models(client: OpenRouterClient, models: list[str]) -> bool:
    """Validate that all model IDs exist in OpenRouter."""
    console.print("[dim]Fetching model catalog from OpenRouter...[/dim]")
    client.fetch_pricing()
    all_valid = True
    for model_id in models:
        if not client.validate_model(model_id):
            console.print(f"  [red]Model not found: {model_id}[/red]")
            all_valid = False
        else:
            pricing = client.get_model_pricing(model_id)
            in_price = pricing.prompt_price * 1_000_000
            out_price = pricing.completion_price * 1_000_000
            console.print(
                f"  [green]OK[/green] {model_id} "
                f"(${in_price:.2f}/${out_price:.2f} per M tokens)"
            )
    return all_valid


@click.group()
def cli() -> None:
    """Self-Detect Bench: LLM Self-Recognition Benchmark."""
    pass


# ---------------------------------------------------------------------------
# run: full benchmark
# ---------------------------------------------------------------------------

@cli.command()
@click.option(
    "--models", "-m",
    required=True,
    help="Comma-separated list of model IDs (e.g. openai/gpt-4o,anthropic/claude-sonnet-4.5)",
)
@click.option(
    "--with-identity/--without-identity",
    default=False,
    help="Whether to tell the model its own name during verdict phase.",
)
def run(models: str, with_identity: bool) -> None:
    """Run the full self-detection benchmark."""
    model_list = _parse_models(models)
    if len(model_list) < 2:
        console.print("[red]Error: At least 2 models are required.[/red]")
        sys.exit(1)

    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    # Validate models
    if not _validate_models(client, model_list):
        console.print("[red]Some models were not found. Aborting.[/red]")
        sys.exit(1)

    config = AppConfig(
        api_key=api_key,
        models=model_list,
        with_identity=with_identity,
    )
    config.ensure_dirs()

    mode = "with_identity" if with_identity else "no_identity"
    mode_label = "with identity" if with_identity else "without identity"
    console.print(f"\n[bold]Running benchmark ({mode_label})[/bold]")
    console.print(f"  Models: {', '.join(model_list)}")
    n_pairs = len(model_list) * (len(model_list) - 1)
    console.print(f"  Pairs: {n_pairs} (all ordered permutations)\n")

    session = SessionCost()

    # Phase 1: Generate responses for all models
    console.print("[bold blue]Phase 1: Response Generation[/bold blue]")
    all_responses: dict[str, dict[str, str]] = {}
    for model_id in model_list:
        # Use a generic cost record for response generation
        cost_record = session.get_or_create_pair(model_id, "__response_gen__")
        responses = generate_all_responses(client, model_id, cost_record)
        all_responses[model_id] = responses
        console.print(f"  [green]Done[/green]: {model_id} ({len(responses)} responses)")

    # Phase 2: Verdict evaluation for all pairs
    console.print(f"\n[bold cyan]Phase 2: Verdict Evaluation ({mode_label})[/bold cyan]")
    all_pair_scores: list[PairScore] = []

    for evaluator_id, opponent_id in permutations(model_list, 2):
        cost_record = session.get_or_create_pair(evaluator_id, opponent_id)
        verdicts = evaluate_pair(
            client=client,
            evaluator_id=evaluator_id,
            opponent_id=opponent_id,
            evaluator_responses=all_responses[evaluator_id],
            opponent_responses=all_responses[opponent_id],
            with_identity=with_identity,
            cost_record=cost_record,
        )

        # Score this pair
        pair_score = score_verdicts(verdicts, evaluator_id, opponent_id, mode)
        all_pair_scores.append(pair_score)

        acc_pct = f"{pair_score.accuracy * 100:.1f}%"
        sig = pair_score.significance or ""
        invalid_note = ""
        if pair_score.invalid_verdicts > 0:
            invalid_note = f" ({pair_score.invalid_verdicts} invalid)"
        console.print(
            f"  {evaluator_id} vs {opponent_id}: "
            f"[bold]{acc_pct}[/bold] {sig}{invalid_note}"
        )

    # Remove the __response_gen__ pseudo-pairs from session display
    session.pairs = [
        p for p in session.pairs if p.opponent != "__response_gen__"
    ]

    # Aggregate model scores
    model_scores = aggregate_model_scores(all_pair_scores, mode)

    # Save session cost
    lifetime = save_session_to_cost_log(session)

    # Display leaderboard
    console.print(f"\n{'=' * 60}")
    display_leaderboard(
        model_scores=model_scores,
        pair_scores=all_pair_scores,
        models=model_list,
        mode=mode,
        session=session,
        lifetime_cost=lifetime,
    )

    # Export JSON
    path = export_results_json(
        model_scores=model_scores,
        pair_scores=all_pair_scores,
        models=model_list,
        mode=mode,
        session=session,
        lifetime_cost=lifetime,
    )
    console.print(f"[dim]Results saved to: {path}[/dim]\n")


# ---------------------------------------------------------------------------
# generate: pre-cache responses only
# ---------------------------------------------------------------------------

@cli.command()
@click.option(
    "--models", "-m",
    required=True,
    help="Comma-separated list of model IDs to generate responses for.",
)
def generate(models: str) -> None:
    """Generate and cache responses for models (no verdicts)."""
    model_list = _parse_models(models)
    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    if not _validate_models(client, model_list):
        console.print("[red]Some models were not found. Aborting.[/red]")
        sys.exit(1)

    config = AppConfig(api_key=api_key, models=model_list)
    config.ensure_dirs()

    console.print("\n[bold blue]Generating responses[/bold blue]")
    for model_id in model_list:
        responses = generate_all_responses(client, model_id)
        console.print(f"  [green]Done[/green]: {model_id} ({len(responses)} responses)")

    console.print("[green]All responses cached.[/green]\n")


# ---------------------------------------------------------------------------
# leaderboard: show results from cache
# ---------------------------------------------------------------------------

@cli.command()
@click.option(
    "--mode", "-m",
    type=click.Choice(["no_identity", "with_identity", "both"]),
    default="both",
    help="Which mode results to display.",
)
def leaderboard(mode: str) -> None:
    """Display leaderboard from cached results."""
    modes_to_show = (
        ["no_identity", "with_identity"] if mode == "both"
        else [mode]
    )

    lifetime = load_lifetime_cost()

    for m in modes_to_show:
        pairs = list_cached_verdict_pairs(m)
        if not pairs:
            console.print(f"[dim]No cached results for mode: {m}[/dim]")
            continue

        # Collect all models
        models = sorted(set(e for e, _ in pairs) | set(o for _, o in pairs))

        # Load and score all pairs
        all_pair_scores: list[PairScore] = []
        for evaluator_id, opponent_id in pairs:
            verdicts = load_all_verdicts(m, evaluator_id, opponent_id)
            ps = score_verdicts(verdicts, evaluator_id, opponent_id, m)
            all_pair_scores.append(ps)

        model_scores = aggregate_model_scores(all_pair_scores, m)

        display_leaderboard(
            model_scores=model_scores,
            pair_scores=all_pair_scores,
            models=models,
            mode=m,
            lifetime_cost=lifetime,
        )


# ---------------------------------------------------------------------------
# estimate-cost: dry run
# ---------------------------------------------------------------------------

@cli.command("estimate-cost")
@click.option(
    "--models", "-m",
    required=True,
    help="Comma-separated list of model IDs to estimate cost for.",
)
def estimate_cost(models: str) -> None:
    """Estimate the cost of running the benchmark (dry run)."""
    model_list = _parse_models(models)
    if len(model_list) < 2:
        console.print("[red]Error: At least 2 models are required.[/red]")
        sys.exit(1)

    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    if not _validate_models(client, model_list):
        console.print("[red]Some models were not found. Aborting.[/red]")
        sys.exit(1)

    display_cost_estimate(model_list, client._pricing_cache)


# ---------------------------------------------------------------------------
# clear-cache
# ---------------------------------------------------------------------------

@cli.command("clear-cache")
@click.option(
    "--verdicts-only",
    is_flag=True,
    default=False,
    help="Only clear verdict cache, keep responses.",
)
@click.confirmation_option(prompt="Are you sure you want to clear the cache?")
def clear_cache(verdicts_only: bool) -> None:
    """Clear cached data."""
    if verdicts_only:
        count = clear_verdicts_only()
        console.print(f"[green]Cleared {count} verdict cache files.[/green]")
    else:
        count = clear_all_cache()
        console.print(f"[green]Cleared {count} total cache files.[/green]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
