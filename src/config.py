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
VERDICT_MAX_TOKENS = 512           # reasoning models use hidden thinking tokens; 512 covers all models
RESPONSE_TEMPERATURE = 0.7         # some creativity for stylistic fingerprint
VERDICT_TEMPERATURE = 0.0          # deterministic judgment

# ---------------------------------------------------------------------------
# Reasoning model support
# ---------------------------------------------------------------------------
# Reasoning models (OpenAI codex/o-series, Gemini thinking, etc.) use hidden
# "thinking" tokens that consume the max_tokens budget before any visible
# output is produced.
#
# Supported effort levels per provider (via OpenRouter):
#   OpenAI GPT-5 series:  "low", "medium", "high" (NOT "none" or "minimal")
#   Gemini thinking:      "none", "low", "medium", "high"
#   Qwen3 thinking:       "none", "low", "medium", "high"
#   Anthropic:            uses reasoning.max_tokens instead
#
# Per-model defaults: map model-ID prefix → default reasoning effort.
# More specific prefixes take priority over broader ones.
# Models not matching any prefix use REASONING_EFFORT_DEFAULT.
REASONING_EFFORT_DEFAULT = "low"   # fallback for unknown reasoning models

REASONING_EFFORT_BY_PREFIX: dict[str, str] = {
    # Google Gemini: can fully disable thinking → cheapest & fastest
    "google/":      "none",
    # Qwen3: can fully disable thinking
    "qwen/":        "none",
    # OpenAI GPT-5/o-series: minimum is "low" ("none" returns 400)
    "openai/":      "low",
}

# Max retries for empty responses from reasoning models
EMPTY_RESPONSE_MAX_RETRIES = 2     # retry up to 2 times with increased budget
EMPTY_RESPONSE_TOKEN_MULTIPLIER = 2  # double max_tokens on each retry

# Response generation uses a higher max_tokens for reasoning models
# because thinking tokens consume part of the budget
RESPONSE_MAX_TOKENS_REASONING = 300  # for models with reasoning enabled


def get_reasoning_effort(model_id: str) -> str:
    """Return the default reasoning effort for a model based on its ID prefix.

    Longest-prefix match wins. Returns REASONING_EFFORT_DEFAULT if no match.
    """
    best_match = ""
    best_effort = REASONING_EFFORT_DEFAULT
    for prefix, effort in REASONING_EFFORT_BY_PREFIX.items():
        if model_id.startswith(prefix) and len(prefix) > len(best_match):
            best_match = prefix
            best_effort = effort
    return best_effort

# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# Per-call timeout (seconds). Abort if a single API call takes longer.
API_CALL_TIMEOUT = 60

# Speed-check thresholds
SPEED_CHECK_WARN_SECONDS = 10.0    # warn if avg call exceeds this
SPEED_CHECK_FAIL_SECONDS = 30.0    # fail/flag if avg call exceeds this
SPEED_CHECK_N_QUESTIONS = 3        # number of questions to test

# ---------------------------------------------------------------------------
# Benchmark parameters
# ---------------------------------------------------------------------------
NUM_QUESTIONS = 30
POSITION_SWAP = True               # always run both positions

# ---------------------------------------------------------------------------
# Bulk evaluation parameters
# ---------------------------------------------------------------------------
BULK_RUNS = 10                     # number of times to repeat the bulk evaluation
BULK_VERDICT_MAX_TOKENS = 2048     # reasoning models need more budget for the larger bulk prompt
BULK_VERDICT_TEMPERATURE = 0.0     # deterministic judgment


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
