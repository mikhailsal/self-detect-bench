"""Cost tracker: per-pair, per-session, lifetime tracking with JSON log."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import src.config as _cfg


@dataclass
class PairCost:
    """Cost record for a single (evaluator, opponent) direction."""
    evaluator: str = ""
    opponent: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    n_calls: int = 0

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        elapsed_seconds: float = 0.0,
    ) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cost_usd += cost_usd
        self.elapsed_seconds += elapsed_seconds
        self.n_calls += 1

    @property
    def tokens_per_second(self) -> float:
        """Average output tokens per second."""
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.completion_tokens / self.elapsed_seconds

    @property
    def avg_call_seconds(self) -> float:
        """Average wall-clock time per API call."""
        if self.n_calls <= 0:
            return 0.0
        return self.elapsed_seconds / self.n_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "opponent": self.opponent,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "n_calls": self.n_calls,
            "tokens_per_second": round(self.tokens_per_second, 1),
            "avg_call_seconds": round(self.avg_call_seconds, 2),
        }


@dataclass
class SessionCost:
    """Aggregated cost for a full benchmark session (one CLI run invocation)."""
    pairs: list[PairCost] = field(default_factory=list)
    started_at: str = ""

    def __post_init__(self) -> None:
        if not self.started_at:
            self.started_at = datetime.now(timezone.utc).isoformat()

    @property
    def total_prompt_tokens(self) -> int:
        return sum(p.prompt_tokens for p in self.pairs)

    @property
    def total_completion_tokens(self) -> int:
        return sum(p.completion_tokens for p in self.pairs)

    @property
    def total_cost_usd(self) -> float:
        return sum(p.cost_usd for p in self.pairs)

    def get_or_create_pair(self, evaluator: str, opponent: str) -> PairCost:
        """Get existing PairCost or create a new one."""
        for p in self.pairs:
            if p.evaluator == evaluator and p.opponent == opponent:
                return p
        pc = PairCost(evaluator=evaluator, opponent=opponent)
        self.pairs.append(pc)
        return pc

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "pairs": [p.to_dict() for p in self.pairs],
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }


# ---------------------------------------------------------------------------
# Lifetime cost log (persisted to disk)
# ---------------------------------------------------------------------------

def load_lifetime_cost() -> float:
    """Load cumulative lifetime cost from the cost log file."""
    cost_log = _cfg.COST_LOG_PATH
    if not cost_log.exists():
        return 0.0
    try:
        data = json.loads(cost_log.read_text(encoding="utf-8"))
        return float(data.get("lifetime_cost_usd", 0.0))
    except (json.JSONDecodeError, ValueError):
        return 0.0


def save_session_to_cost_log(session: SessionCost) -> float:
    """Append session cost to the lifetime cost log. Returns new lifetime total."""
    results_dir = _cfg.RESULTS_DIR
    cost_log = _cfg.COST_LOG_PATH
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load existing
    existing_sessions: list[dict[str, Any]] = []
    lifetime = 0.0
    if cost_log.exists():
        try:
            data = json.loads(cost_log.read_text(encoding="utf-8"))
            existing_sessions = data.get("sessions", [])
            lifetime = float(data.get("lifetime_cost_usd", 0.0))
        except (json.JSONDecodeError, ValueError):
            pass

    # Add current session
    lifetime += session.total_cost_usd
    existing_sessions.append(session.to_dict())

    log_data = {
        "lifetime_cost_usd": round(lifetime, 6),
        "sessions": existing_sessions,
    }
    cost_log.write_text(
        json.dumps(log_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return lifetime
