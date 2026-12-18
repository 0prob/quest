# quest

A Python framework and native desktop UI for generating, scoring, and iterating over research questions to build a structured factor graph and working synthesis of any subject.

## How It Works

1. **Broad Sweep (Round 0):** Generates 52 candidate questions across 10 strategies (`5w1h`, `causal`, `structural`, `stakeholder`, `temporal`, `systems`, `comparative`, `epistemic`, `adversarial`, `teleological`).
2. **Scoring & Selection:** Ranks candidates by **novelty** (token + sequence deduplication), **leverage** (strategy weight + factor importance bump), and **uncertainty reduction** (`1 - confidence`).
3. **Context-Aware Extraction & Synthesis:** Answers batches concurrently (using Anthropic, OpenAI, or Gemini — or manually in offline mode), extracts typed factors (`causal`, `structural`, `actor`, `constraint`, `consequence`, `analogy`, `unknown`), updates confidence on existing factors, links co-occurring factors, and distills a working synthesis with unresolved contradictions.
4. **Factor-Driven Deepening (Round 1+):** Targets the highest-importance, lowest-confidence factors and their `open_threads`, while draining any pending questions and remaining base angles.

State persists atomically to `runs/<subject-slug>.json`.

## Quick Start

```bash
# Launch the native desktop UI (requires PyQt6; works in offline/manual mode or with an API key)
python3 -m quest ui

# Or use the CLI directly
python3 -m quest new "coffee's popularity" --goal "understand global drivers"
python3 -m quest run "coffee's popularity" --rounds 3 --batch 12
python3 -m quest status "coffee's popularity"
python3 -m quest report "coffee's popularity"
python3 -m quest questions "coffee's popularity" --pending
python3 -m quest answer "coffee's popularity" <qid> --text "..." --factor "Caffeine" --factor-kind causal
```

## LLM Providers

The core engine and CLI require no external packages and auto-detect any configured API key (from environment variables or `~/.config/quest/config.json`, configurable in the desktop UI via **Configure AI**):

- `ANTHROPIC_API_KEY` (`QUEST_PROVIDER=anthropic`)
- `OPENAI_API_KEY` (`QUEST_PROVIDER=openai`, optional `OPENAI_BASE_URL` for compatible endpoints)
- `GEMINI_API_KEY` (`QUEST_PROVIDER=gemini`)
- `QUEST_MODEL` to override the default model for the active provider.

Without an API key, `quest` runs in **offline/manual mode**: it generates and scores each round's batch as `pending` so you can answer questions via the native desktop UI or `quest answer`.

## Testing

```bash
python3 -m pytest -v
```
