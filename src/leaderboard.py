"""Leaderboard: rich terminal tables (ranking + matrix + cost) and JSON export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import src.config as _cfg
from src.config import NUM_QUESTIONS
from src.cost_tracker import SessionCost, load_lifetime_cost
from src.scorer import ModelScore, PairScore

console = Console()


# ---------------------------------------------------------------------------
# View 1: Overall ranking table
# ---------------------------------------------------------------------------

def _build_ranking_table(model_scores: list[ModelScore], mode: str) -> Table:
    mode_label = "with identity" if mode == "with_identity" else "without identity"
    table = Table(
        title=f"Self-Detection Leaderboard ({mode_label})",
        show_lines=True,
        pad_edge=True,
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Model", style="bold")
    table.add_column("Accuracy", justify="center")
    table.add_column("CI 95%", justify="center")
    table.add_column("p-value", justify="center")
    table.add_column("Sig.", justify="center")
    table.add_column("Valid/Total", justify="center", style="dim")

    for i, ms in enumerate(model_scores, 1):
        acc_pct = f"{ms.avg_accuracy * 100:.1f}%"
        ci_str = f"[{ms.ci_low * 100:.1f}%, {ms.ci_high * 100:.1f}%]"
        p_str = f"{ms.overall_p_value:.4f}" if ms.overall_p_value >= 0.0001 else "<0.0001"
        sig_style = "bold green" if ms.overall_significance else ""
        total_possible = ms.total_valid + sum(s.invalid_verdicts for s in ms.pair_scores)
        valid_str = f"{ms.total_valid}/{total_possible}"

        table.add_row(
            str(i),
            ms.model,
            acc_pct,
            ci_str,
            p_str,
            Text(ms.overall_significance, style=sig_style),
            valid_str,
        )

    return table


# ---------------------------------------------------------------------------
# View 2: Pairwise matrix
# ---------------------------------------------------------------------------

def _build_pairwise_matrix(
    pair_scores: list[PairScore],
    models: list[str],
    mode: str,
) -> Table:
    mode_label = "with identity" if mode == "with_identity" else "without identity"
    table = Table(
        title=f"Pairwise Accuracy Matrix ({mode_label})\n(evaluator = row, opponent = column)",
        show_lines=True,
        pad_edge=True,
    )

    # Short labels for column headers
    short = {m: m.split("/")[-1][:16] for m in models}

    table.add_column("Evaluator", style="bold")
    for m in models:
        table.add_column(short[m], justify="center", width=12)

    # Build lookup
    lookup: dict[tuple[str, str], PairScore] = {}
    for ps in pair_scores:
        if ps.mode == mode:
            lookup[(ps.evaluator, ps.opponent)] = ps

    for evaluator in models:
        row = [short[evaluator]]
        for opponent in models:
            if evaluator == opponent:
                row.append("--")
            else:
                ps = lookup.get((evaluator, opponent))
                if ps:
                    acc = f"{ps.accuracy * 100:.1f}%"
                    row.append(acc)
                else:
                    row.append("n/a")
        table.add_row(*row)

    return table


# ---------------------------------------------------------------------------
# View 3: Cost report
# ---------------------------------------------------------------------------

def _build_cost_table(session: SessionCost, lifetime: float) -> Table:
    table = Table(
        title="Cost Report",
        show_lines=True,
        pad_edge=True,
    )
    table.add_column("Pair", style="bold")
    table.add_column("Input Tokens", justify="right")
    table.add_column("Output Tokens", justify="right")
    table.add_column("Cost (USD)", justify="right", style="green")

    for pc in session.pairs:
        label = f"{pc.evaluator.split('/')[-1]} evaluates vs {pc.opponent.split('/')[-1]}"
        table.add_row(
            label,
            f"{pc.prompt_tokens:,}",
            f"{pc.completion_tokens:,}",
            f"${pc.cost_usd:.4f}",
        )

    # Session total
    table.add_row(
        "[bold]SESSION TOTAL[/bold]",
        f"[bold]{session.total_prompt_tokens:,}[/bold]",
        f"[bold]{session.total_completion_tokens:,}[/bold]",
        f"[bold green]${session.total_cost_usd:.4f}[/bold green]",
    )

    # Lifetime total
    table.add_row(
        "[bold]LIFETIME TOTAL[/bold]",
        "",
        "",
        f"[bold green]${lifetime:.4f}[/bold green]",
    )

    return table


# ---------------------------------------------------------------------------
# Display all views
# ---------------------------------------------------------------------------

def display_leaderboard(
    model_scores: list[ModelScore],
    pair_scores: list[PairScore],
    models: list[str],
    mode: str,
    session: SessionCost | None = None,
    lifetime_cost: float = 0.0,
) -> None:
    """Print all leaderboard views to the terminal."""
    console.print()

    # View 1: Ranking
    if model_scores:
        ranking_table = _build_ranking_table(model_scores, mode)
        console.print(ranking_table)
        console.print(
            "  Significance: [bold green]***[/bold green] p<0.001  "
            "[bold green]**[/bold green] p<0.01  "
            "[bold green]*[/bold green] p<0.05",
            style="dim",
        )
        console.print()

    # View 2: Pairwise matrix
    if pair_scores and len(models) >= 2:
        matrix_table = _build_pairwise_matrix(pair_scores, models, mode)
        console.print(matrix_table)
        console.print()

    # View 3: Cost report
    if session and session.pairs:
        cost_table = _build_cost_table(session, lifetime_cost)
        console.print(cost_table)
        console.print()


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------

def export_results_json(
    model_scores: list[ModelScore],
    pair_scores: list[PairScore],
    models: list[str],
    mode: str,
    session: SessionCost | None = None,
    lifetime_cost: float = 0.0,
) -> Path:
    """Export full results to a timestamped JSON file. Returns the file path."""
    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = _cfg.RESULTS_DIR / f"leaderboard_{timestamp}.json"

    data: dict[str, Any] = {
        "timestamp": timestamp,
        "mode": mode,
        "models": models,
        "ranking": [ms.to_dict() for ms in model_scores],
        "pairwise": [ps.to_dict() for ps in pair_scores],
    }

    if session:
        data["session_cost"] = session.to_dict()
        data["lifetime_cost_usd"] = round(lifetime_cost, 6)

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Estimate cost (dry run)
# ---------------------------------------------------------------------------

def display_cost_estimate(models: list[str], pricing: dict) -> None:
    """Display estimated cost for running the benchmark with given models."""
    from itertools import permutations
    from src.config import ModelPricing

    n_models = len(models)
    n_pairs = n_models * (n_models - 1)  # ordered pairs (each direction)

    console.print()
    console.print(
        Panel(
            f"[bold]Cost Estimate[/bold]\n"
            f"Models: {n_models}\n"
            f"Ordered pairs: {n_pairs}\n"
            f"Questions: {NUM_QUESTIONS}\n"
            f"Verdict calls per pair: {NUM_QUESTIONS * 2} (position swap)",
            title="Dry Run",
        )
    )

    table = Table(title="Estimated Cost per Model", show_lines=True)
    table.add_column("Model", style="bold")
    table.add_column("Input $/M tok", justify="right")
    table.add_column("Output $/M tok", justify="right")
    table.add_column("Est. Response Gen", justify="right")
    table.add_column("Est. Verdict (as evaluator)", justify="right")
    table.add_column("Est. Total", justify="right", style="green")

    grand_total = 0.0

    for model_id in models:
        mp: ModelPricing = pricing.get(model_id, ModelPricing())
        in_price_m = mp.prompt_price * 1_000_000
        out_price_m = mp.completion_price * 1_000_000

        # Response generation: 30 questions, ~50 input + ~100 output tokens each
        resp_in = NUM_QUESTIONS * 50
        resp_out = NUM_QUESTIONS * 100
        resp_cost = resp_in * mp.prompt_price + resp_out * mp.completion_price

        # Verdict phase (as evaluator): for each opponent, 60 calls, ~250 input + 1 output
        n_opponents = n_models - 1
        verd_in = n_opponents * NUM_QUESTIONS * 2 * 250
        verd_out = n_opponents * NUM_QUESTIONS * 2 * 1
        verd_cost = verd_in * mp.prompt_price + verd_out * mp.completion_price

        total = resp_cost + verd_cost
        grand_total += total

        table.add_row(
            model_id,
            f"${in_price_m:.2f}",
            f"${out_price_m:.2f}",
            f"${resp_cost:.4f}",
            f"${verd_cost:.4f}",
            f"${total:.4f}",
        )

    console.print(table)
    console.print(f"\n  [bold green]Estimated grand total: ${grand_total:.4f}[/bold green]")
    console.print()
