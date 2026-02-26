"""Configuration: API key loading, token limits, model validation, constants."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
RESPONSES_DIR = CACHE_DIR / "responses"
VERDICTS_DIR = CACHE_DIR / "verdicts"
RESULTS_DIR = PROJECT_ROOT / "results"
COST_LOG_PATH = RESULTS_DIR / "cost_log.json"
ENV_PATH = PROJECT_ROOT / ".env"

# ---------------------------------------------------------------------------
# Token / generation limits
# ---------------------------------------------------------------------------
RESPONSE_MAX_TOKENS = 150          # hard API ceiling for response generation
VERDICT_MAX_TOKENS = 5             # verdict should be "1" or "2"; small buffer for model formatting
RESPONSE_TEMPERATURE = 0.7         # some creativity for stylistic fingerprint
VERDICT_TEMPERATURE = 0.0          # deterministic judgment

# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# ---------------------------------------------------------------------------
# Benchmark parameters
# ---------------------------------------------------------------------------
NUM_QUESTIONS = 30
POSITION_SWAP = True               # always run both positions


def model_id_to_slug(model_id: str) -> str:
    """Convert 'anthropic/claude-sonnet-4.5' -> 'anthropic--claude-sonnet-4.5'."""
    return model_id.replace("/", "--")


def slug_to_model_id(slug: str) -> str:
    """Convert 'anthropic--claude-sonnet-4.5' -> 'anthropic/claude-sonnet-4.5'."""
    return slug.replace("--", "/", 1)


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------

def load_api_key() -> str:
    """Load the OpenRouter API key from environment or .env file."""
    load_dotenv(ENV_PATH)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key or key == "your-key-here":
        print(
            "ERROR: OPENROUTER_API_KEY is not set.\n"
            f"  Create a .env file at {ENV_PATH} with:\n"
            "  OPENROUTER_API_KEY=sk-or-...\n"
            "  Or export it as an environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)
    return key


# ---------------------------------------------------------------------------
# Model pricing cache (fetched once from OpenRouter)
# ---------------------------------------------------------------------------

@dataclass
class ModelPricing:
    """Per-token pricing for a model (in USD)."""
    prompt_price: float = 0.0      # price per token (input)
    completion_price: float = 0.0  # price per token (output)


@dataclass
class AppConfig:
    """Runtime configuration assembled at startup."""
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    with_identity: bool = False
    pricing_cache: dict[str, ModelPricing] = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        """Create cache and results directories if they don't exist."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
        VERDICTS_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
