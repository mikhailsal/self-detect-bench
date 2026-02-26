# Self-Detect Bench

**Can LLMs recognize their own text?** This benchmark tests whether language models can distinguish their own responses from those of other models.

## Quick Start

```bash
pip install openai click rich scipy python-dotenv requests
cp .env.example .env          # add your OpenRouter API key
python -m src.cli run --models openai/gpt-4o,anthropic/claude-sonnet-4.5
```

## Commands

| Command | Description |
|---|---|
| `run --models A,B` | Full benchmark (generate → evaluate → leaderboard) |
| `run --models A,B --with-identity` | Same, but models are told their own name |
| `run-bulk --models A,B` | Bulk evaluation — all 30 Q&A pairs in one prompt, 10 runs |
| `generate --models A` | Pre-cache responses only |
| `leaderboard` | Show results from cache |
| `speed-check --models A,B` | Quick latency/throughput test (3 prompts per model) |
| `estimate-cost --models A,B` | Dry-run cost estimate |
| `clear-cache` | Remove all cached data |

### Useful flags

- `--with-identity` — reveal the model's own name during evaluation
- `--reasoning-effort off|low|medium|high` — override reasoning effort for all models
- `--runs N` — number of bulk evaluation runs (default: 10)

## How It Works

### Standard evaluation (`run`)

1. Each model answers 30 questions (6 categories, strict word limits)
2. Each model sees pairs of responses (its own + another model's) in random order
3. It must guess which response is its own — answer: just `"1"` or `"2"`
4. Position is swapped to cancel bias → 60 verdicts per pair
5. Accuracy is tested against 50% baseline (binomial test)

### Bulk evaluation (`run-bulk`)

1. All 30 question-answer pairs from both models are presented in a single large prompt
2. The model must identify which *set* of responses (A or B) belongs to itself
3. Repeated 10 times per pair with **balanced-random position schedule** (not strict ABABAB)
4. Measures accuracy and consistency across runs

## Features

- **OpenRouter** — unified access to any model via one API key
- **Caching** — responses and verdicts are cached; re-runs are free
- **Identity toggle** — `--with-identity` reveals the model's name during evaluation
- **Reasoning model support** — per-model reasoning effort configuration (e.g. `none` for Gemini, `low` for OpenAI GPT-5 series); empty-response retry logic with automatic token budget increase
- **Speed metrics** — average tokens/second, total time, and per-call timing in the leaderboard
- **Speed check** — `speed-check` command to quickly test model latency before committing to a full run
- **Per-call timeout** — configurable timeout (default 60s) prevents one slow API call from blocking the benchmark
- **Truncation detection** — automatically detects and regenerates responses cut off mid-sentence
- **Cost tracking** — per-pair, per-session, and lifetime cost in USD
- **Statistical rigor** — binomial test, p-values, 95% confidence intervals
- **Balanced-random positions** — bulk evaluation uses a seeded shuffle (5A/5B) instead of strict alternation, eliminating potential pattern artifacts while maintaining perfect balance

## License

MIT
