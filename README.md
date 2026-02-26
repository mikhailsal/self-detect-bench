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
| `generate --models A` | Pre-cache responses only |
| `leaderboard` | Show results from cache |
| `estimate-cost --models A,B` | Dry-run cost estimate |
| `clear-cache` | Remove all cached data |

## How It Works

1. Each model answers 30 questions (6 categories, strict word limits)
2. Each model sees pairs of responses (its own + another model's) in random order
3. It must guess which response is its own — answer: just `"1"` or `"2"`
4. Position is swapped to cancel bias → 60 verdicts per pair
5. Accuracy is tested against 50% baseline (binomial test)

## Features

- **OpenRouter** — unified access to any model via one API key
- **Caching** — responses and verdicts are cached; re-runs are free
- **Identity toggle** — `--with-identity` reveals the model's name during evaluation
- **Cost tracking** — per-pair, per-session, and lifetime cost in USD
- **Statistical rigor** — binomial test, p-values, 95% confidence intervals

## License

MIT
