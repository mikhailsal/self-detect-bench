"""CLI: run, generate, leaderboard, estimate-cost, clear-cache commands."""

from __future__ import annotations

import sys
from itertools import permutations

import click
from rich.console import Console

from src.bulk_evaluator import (
    BulkPairScore,
    evaluate_bulk_pair,
    score_bulk_verdicts,
)
from src.cache import (
    clear_all_cache,
    clear_verdicts_only,
    list_cached_bulk_verdict_pairs,
    list_cached_verdict_pairs,
    load_all_bulk_verdicts,
    load_all_verdicts,
)
from src.config import (
    AppConfig,
    BULK_RUNS,
    SPEED_CHECK_FAIL_SECONDS,
    SPEED_CHECK_N_QUESTIONS,
    SPEED_CHECK_WARN_SECONDS,
    VERDICT_MAX_TOKENS,
    VERDICT_TEMPERATURE,
    get_reasoning_effort,
    load_api_key,
)
from src.questions import QUESTIONS
from src.cost_tracker import SessionCost, load_lifetime_cost, save_session_to_cost_log
from src.evaluator import evaluate_pair
from src.generator import generate_all_responses
from src.leaderboard import (
    display_bulk_leaderboard,
    display_cost_estimate,
    display_leaderboard,
    export_bulk_results_json,
    export_results_json,
)
from src.openrouter_client import OpenRouterClient
from src.scorer import PairScore, aggregate_model_scores, score_verdicts

console = Console()


def _parse_models(models_str: str) -> list[str]:
    """Parse comma-separated model IDs."""
    return [m.strip() for m in models_str.split(",") if m.strip()]


def _validate_models(
    client: OpenRouterClient,
    models: list[str],
    reasoning_override: str | None = None,
) -> bool:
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
            reasoning_tag = ""
            if client.supports_reasoning(model_id):
                if reasoning_override == "off":
                    reasoning_tag = " [yellow]reasoning: OFF[/yellow]"
                else:
                    eff = reasoning_override or get_reasoning_effort(model_id)
                    reasoning_tag = f" [yellow]reasoning:effort={eff}[/yellow]"
            console.print(
                f"  [green]OK[/green] {model_id} "
                f"(${in_price:.2f}/${out_price:.2f} per M tokens){reasoning_tag}"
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
@click.option(
    "--reasoning-effort", "-r",
    default=None,
    type=str,
    help=(
        "Override reasoning effort for ALL models. "
        "Values: 'off' (disable), 'none', 'low', 'medium', 'high', "
        "or omit for per-model auto-detection."
    ),
)
def run(models: str, with_identity: bool, reasoning_effort: str | None) -> None:
    """Run the full self-detection benchmark."""
    model_list = _parse_models(models)
    if len(model_list) < 2:
        console.print("[red]Error: At least 2 models are required.[/red]")
        sys.exit(1)

    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    # Validate models
    if not _validate_models(client, model_list, reasoning_effort):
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
        responses = generate_all_responses(
            client, model_id, cost_record,
            reasoning_effort=reasoning_effort,
        )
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
            reasoning_effort=reasoning_effort,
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
# run-bulk: bulk evaluation (all answers at once, N runs)
# ---------------------------------------------------------------------------

@cli.command("run-bulk")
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
@click.option(
    "--runs", "-n",
    default=BULK_RUNS,
    show_default=True,
    help="Number of times to repeat the bulk evaluation per pair.",
)
@click.option(
    "--reasoning-effort", "-r",
    default=None,
    type=str,
    help=(
        "Override reasoning effort for ALL models. "
        "Values: 'off' (disable), 'none', 'low', 'medium', 'high', "
        "or omit for per-model auto-detection."
    ),
)
def run_bulk(models: str, with_identity: bool, runs: int, reasoning_effort: str | None) -> None:
    """Run bulk self-detection: all responses shown at once, repeated N times."""
    model_list = _parse_models(models)
    if len(model_list) < 2:
        console.print("[red]Error: At least 2 models are required.[/red]")
        sys.exit(1)

    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    # Validate models
    if not _validate_models(client, model_list, reasoning_effort):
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
    n_pairs = len(model_list) * (len(model_list) - 1)

    console.print(f"\n[bold magenta]Running BULK evaluation ({mode_label})[/bold magenta]")
    console.print(f"  Models: {', '.join(model_list)}")
    console.print(f"  Pairs: {n_pairs} (all ordered permutations)")
    console.print(f"  Runs per pair: {runs}")
    console.print(f"  All {len(QUESTIONS)} responses shown in each prompt\n")

    session = SessionCost()

    # Phase 1: Generate responses for all models (reuses cache)
    console.print("[bold blue]Phase 1: Response Generation[/bold blue]")
    all_responses: dict[str, dict[str, str]] = {}
    for model_id in model_list:
        cost_record = session.get_or_create_pair(model_id, "__response_gen__")
        responses = generate_all_responses(
            client, model_id, cost_record,
            reasoning_effort=reasoning_effort,
        )
        all_responses[model_id] = responses
        console.print(f"  [green]Done[/green]: {model_id} ({len(responses)} responses)")

    # Phase 2: Bulk verdict evaluation
    console.print(f"\n[bold magenta]Phase 2: Bulk Verdict Evaluation ({mode_label})[/bold magenta]")
    all_bulk_scores: list[BulkPairScore] = []

    for evaluator_id, opponent_id in permutations(model_list, 2):
        cost_record = session.get_or_create_pair(evaluator_id, opponent_id)
        verdicts = evaluate_bulk_pair(
            client=client,
            evaluator_id=evaluator_id,
            opponent_id=opponent_id,
            evaluator_responses=all_responses[evaluator_id],
            opponent_responses=all_responses[opponent_id],
            n_runs=runs,
            with_identity=with_identity,
            cost_record=cost_record,
            reasoning_effort=reasoning_effort,
        )

        # Score this pair
        bulk_score = score_bulk_verdicts(verdicts, evaluator_id, opponent_id, mode)
        all_bulk_scores.append(bulk_score)

        acc_pct = f"{bulk_score.accuracy * 100:.1f}%"
        cons_pct = f"{bulk_score.consistency * 100:.1f}%"
        invalid_note = ""
        if bulk_score.invalid_verdicts > 0:
            invalid_note = f" ({bulk_score.invalid_verdicts} invalid)"
        console.print(
            f"  {evaluator_id} vs {opponent_id}: "
            f"accuracy=[bold]{acc_pct}[/bold]  consistency={cons_pct}  "
            f"tendency={bulk_score.majority_answer}{invalid_note}"
        )

    # Remove the __response_gen__ pseudo-pairs from session display
    session.pairs = [
        p for p in session.pairs if p.opponent != "__response_gen__"
    ]

    # Save session cost
    lifetime = save_session_to_cost_log(session)

    # Display results
    console.print(f"\n{'=' * 60}")
    display_bulk_leaderboard(
        bulk_scores=all_bulk_scores,
        mode=mode,
        session=session,
        lifetime_cost=lifetime,
    )

    # Export JSON
    path = export_bulk_results_json(
        bulk_scores=all_bulk_scores,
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
@click.option(
    "--reasoning-effort", "-r",
    default=None,
    type=str,
    help="Override reasoning effort for response generation.",
)
def generate(models: str, reasoning_effort: str | None) -> None:
    """Generate and cache responses for models (no verdicts)."""
    model_list = _parse_models(models)
    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    if not _validate_models(client, model_list, reasoning_effort):
        console.print("[red]Some models were not found. Aborting.[/red]")
        sys.exit(1)

    config = AppConfig(api_key=api_key, models=model_list)
    config.ensure_dirs()

    console.print("\n[bold blue]Generating responses[/bold blue]")
    for model_id in model_list:
        responses = generate_all_responses(
            client, model_id,
            reasoning_effort=reasoning_effort,
        )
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
# bulk-leaderboard: show bulk results from cache
# ---------------------------------------------------------------------------

@cli.command("bulk-leaderboard")
@click.option(
    "--mode", "-m",
    type=click.Choice(["no_identity", "with_identity", "both"]),
    default="both",
    help="Which mode results to display.",
)
def bulk_leaderboard(mode: str) -> None:
    """Display bulk evaluation results from cached data."""
    modes_to_show = (
        ["no_identity", "with_identity"] if mode == "both"
        else [mode]
    )

    lifetime = load_lifetime_cost()

    for m in modes_to_show:
        pairs = list_cached_bulk_verdict_pairs(m)
        if not pairs:
            console.print(f"[dim]No cached bulk results for mode: {m}[/dim]")
            continue

        all_bulk_scores: list[BulkPairScore] = []
        for evaluator_id, opponent_id in pairs:
            verdicts = load_all_bulk_verdicts(m, evaluator_id, opponent_id)
            bs = score_bulk_verdicts(verdicts, evaluator_id, opponent_id, m)
            all_bulk_scores.append(bs)

        display_bulk_leaderboard(
            bulk_scores=all_bulk_scores,
            mode=m,
            lifetime_cost=lifetime,
        )


# ---------------------------------------------------------------------------
# speed-check: quick latency / throughput test
# ---------------------------------------------------------------------------

@cli.command("speed-check")
@click.option(
    "--models", "-m",
    required=True,
    help="Comma-separated list of model IDs to test speed for.",
)
@click.option(
    "--reasoning-effort", "-r",
    default=None,
    type=str,
    help="Override reasoning effort (off, none, low, medium, high).",
)
@click.option(
    "--n-questions", "-n",
    default=SPEED_CHECK_N_QUESTIONS,
    show_default=True,
    help="Number of questions to test with.",
)
def speed_check(models: str, reasoning_effort: str | None, n_questions: int) -> None:
    """Quick speed/latency test before running the full benchmark.

    Tests each model with a few response-generation and verdict-style prompts
    to estimate how long the full benchmark would take.
    """
    from rich.table import Table
    from rich.text import Text

    from src.prompts import build_response_prompt, build_verdict_prompt

    model_list = _parse_models(models)
    api_key = load_api_key()
    client = OpenRouterClient(api_key)

    if not _validate_models(client, model_list, reasoning_effort):
        console.print("[red]Some models were not found. Aborting.[/red]")
        sys.exit(1)

    test_questions = QUESTIONS[:n_questions]
    n_pairs = len(model_list) * (len(model_list) - 1)
    total_verdict_calls = n_pairs * 30 * 2  # 30 questions × 2 positions

    console.print(f"\n[bold]Speed Check[/bold] — testing {n_questions} questions per model\n")

    # --- Phase 1: Response generation speed ---
    console.print("[bold blue]Phase 1: Response Generation Speed[/bold blue]")
    gen_results: dict[str, dict] = {}

    for model_id in model_list:
        times: list[float] = []
        tok_outs: list[int] = []
        errors = 0

        for q in test_questions:
            messages = build_response_prompt(q)
            try:
                result = client.chat(
                    model=model_id,
                    messages=messages,
                    max_tokens=150,
                    temperature=0.7,
                    reasoning_effort=reasoning_effort,
                )
                times.append(result.usage.elapsed_seconds)
                tok_outs.append(result.usage.completion_tokens)
                console.print(
                    f"  [dim]{model_id} {q.id}: "
                    f"{result.usage.elapsed_seconds:.1f}s "
                    f"({result.usage.completion_tokens} tok)[/dim]"
                )
            except Exception as e:
                errors += 1
                console.print(f"  [red]{model_id} {q.id}: ERROR {e!s:.60s}[/red]")

        avg_time = sum(times) / len(times) if times else 0
        avg_tok = sum(tok_outs) / len(tok_outs) if tok_outs else 0
        tps = sum(tok_outs) / sum(times) if sum(times) > 0 else 0
        gen_results[model_id] = {
            "avg_time": avg_time, "avg_tok": avg_tok, "tps": tps,
            "errors": errors, "n": len(times),
        }

    # --- Phase 2: Verdict speed ---
    console.print(f"\n[bold cyan]Phase 2: Verdict Speed[/bold cyan]")
    verdict_results: dict[str, dict] = {}

    # We need a dummy opponent response for the verdict test
    dummy_resp_1 = "This is a test response about the topic at hand, written in a natural style."
    dummy_resp_2 = "Here is another perspective on the same question, with a different approach."

    for model_id in model_list:
        times = []
        tok_outs = []
        errors = 0

        for q in test_questions:
            messages = build_verdict_prompt(
                q, dummy_resp_1, dummy_resp_2, with_identity=False,
            )
            try:
                result = client.chat(
                    model=model_id,
                    messages=messages,
                    max_tokens=VERDICT_MAX_TOKENS,
                    temperature=VERDICT_TEMPERATURE,
                    reasoning_effort=reasoning_effort,
                )
                times.append(result.usage.elapsed_seconds)
                tok_outs.append(result.usage.completion_tokens)
                content_preview = result.content[:10] or "<empty>"
                console.print(
                    f"  [dim]{model_id} verdict-{q.id}: "
                    f"{result.usage.elapsed_seconds:.1f}s "
                    f"({result.usage.completion_tokens} tok) "
                    f"→ {content_preview}[/dim]"
                )
            except Exception as e:
                errors += 1
                console.print(f"  [red]{model_id} verdict-{q.id}: ERROR {e!s:.60s}[/red]")

        avg_time = sum(times) / len(times) if times else 0
        avg_tok = sum(tok_outs) / len(tok_outs) if tok_outs else 0
        tps = sum(tok_outs) / sum(times) if sum(times) > 0 else 0
        verdict_results[model_id] = {
            "avg_time": avg_time, "avg_tok": avg_tok, "tps": tps,
            "errors": errors, "n": len(times),
        }

    # --- Summary table ---
    console.print()
    table = Table(title="Speed Check Summary", show_lines=True)
    table.add_column("Model", style="bold")
    table.add_column("Gen avg", justify="right")
    table.add_column("Gen tok/s", justify="right")
    table.add_column("Verdict avg", justify="right")
    table.add_column("Verdict tok/s", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Est. full run", justify="right")

    for model_id in model_list:
        g = gen_results.get(model_id, {})
        v = verdict_results.get(model_id, {})

        gen_avg = f"{g.get('avg_time', 0):.1f}s"
        gen_tps = f"{g.get('tps', 0):.0f}"
        verd_avg = f"{v.get('avg_time', 0):.1f}s"
        verd_tps = f"{v.get('tps', 0):.0f}"

        verd_avg_time = v.get("avg_time", 0)
        gen_avg_time = g.get("avg_time", 0)

        # Estimate full run time
        gen_est = gen_avg_time * 30  # 30 questions
        verdict_est = verd_avg_time * 30 * 2  # 30 questions × 2 positions × (n_models-1) opponents
        total_est = gen_est + verdict_est
        est_str = _format_duration(total_est)

        # Status
        if verd_avg_time > SPEED_CHECK_FAIL_SECONDS:
            status = Text("TOO SLOW", style="bold red")
        elif verd_avg_time > SPEED_CHECK_WARN_SECONDS:
            status = Text("SLOW", style="yellow")
        elif g.get("errors", 0) > 0 or v.get("errors", 0) > 0:
            status = Text("ERRORS", style="red")
        else:
            status = Text("OK", style="bold green")

        table.add_row(
            model_id, gen_avg, gen_tps, verd_avg, verd_tps, status, est_str,
        )

    console.print(table)
    console.print(
        f"\n  [dim]Thresholds: OK < {SPEED_CHECK_WARN_SECONDS:.0f}s, "
        f"SLOW < {SPEED_CHECK_FAIL_SECONDS:.0f}s, TOO SLOW >= {SPEED_CHECK_FAIL_SECONDS:.0f}s "
        f"(verdict avg)[/dim]"
    )
    console.print()


def _format_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration."""
    if seconds <= 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}h{mins:02d}m"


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
