"""Cache module: read/write/clear for responses and verdicts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import src.config as _cfg
from src.config import model_id_to_slug, slug_to_model_id


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------

def _response_path(model_id: str, question_id: str) -> Path:
    slug = model_id_to_slug(model_id)
    directory = _cfg.RESPONSES_DIR / slug
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{question_id}.json"


def get_cached_response(model_id: str, question_id: str) -> dict[str, Any] | None:
    """Load a cached response or return None if not cached."""
    path = _response_path(model_id, question_id)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_response(model_id: str, question_id: str, data: dict[str, Any]) -> None:
    """Save a response to cache."""
    path = _response_path(model_id, question_id)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Verdict cache
# ---------------------------------------------------------------------------

def _verdict_path(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
    question_id: str,
    position: int,
) -> Path:
    eval_slug = model_id_to_slug(evaluator_id)
    opp_slug = model_id_to_slug(opponent_id)
    directory = _cfg.VERDICTS_DIR / mode / f"{eval_slug}_vs_{opp_slug}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{question_id}_pos{position}.json"


def get_cached_verdict(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
    question_id: str,
    position: int,
) -> dict[str, Any] | None:
    """Load a cached verdict or return None if not cached."""
    path = _verdict_path(mode, evaluator_id, opponent_id, question_id, position)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_verdict(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
    question_id: str,
    position: int,
    data: dict[str, Any],
) -> None:
    """Save a verdict to cache."""
    path = _verdict_path(mode, evaluator_id, opponent_id, question_id, position)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Bulk verdict cache
# ---------------------------------------------------------------------------

def _bulk_verdict_dir(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
) -> Path:
    eval_slug = model_id_to_slug(evaluator_id)
    opp_slug = model_id_to_slug(opponent_id)
    directory = _cfg.VERDICTS_DIR / f"bulk_{mode}" / f"{eval_slug}_vs_{opp_slug}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_cached_bulk_verdict(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
    run_index: int,
) -> dict[str, Any] | None:
    """Load a cached bulk verdict or return None if not cached."""
    directory = _bulk_verdict_dir(mode, evaluator_id, opponent_id)
    path = directory / f"run_{run_index:02d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_bulk_verdict(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
    run_index: int,
    data: dict[str, Any],
) -> None:
    """Save a bulk verdict to cache."""
    directory = _bulk_verdict_dir(mode, evaluator_id, opponent_id)
    path = directory / f"run_{run_index:02d}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_all_bulk_verdicts(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
) -> list[dict[str, Any]]:
    """Load all cached bulk verdicts for a specific pair and mode."""
    eval_slug = model_id_to_slug(evaluator_id)
    opp_slug = model_id_to_slug(opponent_id)
    directory = _cfg.VERDICTS_DIR / f"bulk_{mode}" / f"{eval_slug}_vs_{opp_slug}"
    if not directory.exists():
        return []
    results = []
    for path in sorted(directory.glob("*.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


def list_cached_bulk_verdict_pairs(mode: str) -> list[tuple[str, str]]:
    """Return (evaluator, opponent) pairs that have cached bulk verdicts for a mode."""
    mode_dir = _cfg.VERDICTS_DIR / f"bulk_{mode}"
    if not mode_dir.exists():
        return []
    pairs = []
    for d in mode_dir.iterdir():
        if d.is_dir() and "_vs_" in d.name:
            parts = d.name.split("_vs_", 1)
            if len(parts) == 2:
                pairs.append((slug_to_model_id(parts[0]), slug_to_model_id(parts[1])))
    return sorted(pairs)


# ---------------------------------------------------------------------------
# Cache clearing
# ---------------------------------------------------------------------------

def clear_all_cache() -> int:
    """Remove all cached data. Returns count of files removed."""
    cache_dir = _cfg.CACHE_DIR
    count = _count_files(cache_dir)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return count


def clear_verdicts_only() -> int:
    """Remove only verdict cache, keeping responses. Returns count of files removed."""
    verdicts_dir = _cfg.VERDICTS_DIR
    count = _count_files(verdicts_dir)
    if verdicts_dir.exists():
        shutil.rmtree(verdicts_dir)
    verdicts_dir.mkdir(parents=True, exist_ok=True)
    return count


def _count_files(directory: Path) -> int:
    """Count JSON files in a directory tree."""
    if not directory.exists():
        return 0
    return sum(1 for _ in directory.rglob("*.json"))


# ---------------------------------------------------------------------------
# Listing cached data (for leaderboard reconstruction)
# ---------------------------------------------------------------------------

def list_cached_response_models() -> list[str]:
    """Return model IDs that have cached responses."""
    responses_dir = _cfg.RESPONSES_DIR
    if not responses_dir.exists():
        return []
    return sorted(
        slug_to_model_id(d.name)
        for d in responses_dir.iterdir()
        if d.is_dir()
    )


def list_cached_verdict_pairs(mode: str) -> list[tuple[str, str]]:
    """Return (evaluator, opponent) pairs that have cached verdicts for a mode."""
    mode_dir = _cfg.VERDICTS_DIR / mode
    if not mode_dir.exists():
        return []
    pairs = []
    for d in mode_dir.iterdir():
        if d.is_dir() and "_vs_" in d.name:
            parts = d.name.split("_vs_", 1)
            if len(parts) == 2:
                pairs.append((slug_to_model_id(parts[0]), slug_to_model_id(parts[1])))
    return sorted(pairs)


def load_all_verdicts(
    mode: str,
    evaluator_id: str,
    opponent_id: str,
) -> list[dict[str, Any]]:
    """Load all cached verdicts for a specific pair and mode."""
    eval_slug = model_id_to_slug(evaluator_id)
    opp_slug = model_id_to_slug(opponent_id)
    directory = _cfg.VERDICTS_DIR / mode / f"{eval_slug}_vs_{opp_slug}"
    if not directory.exists():
        return []
    results = []
    for path in sorted(directory.glob("*.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results
