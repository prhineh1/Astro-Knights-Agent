# Astro Knights Agent

LLM agent interface, card-text RAG context builder, structured-output decision loop, and fixed-seed evaluation harness for *Astro Knights* (Phase 2).

Built on top of the deterministic rules engine in [`Astro-Knights-Engine`](https://github.com/prhineh1/Astro-Knights-Engine).

## Scope (Phase 2)

Phase 2 connects an LLM decision-maker to `astro-knights-engine` while keeping all rules enforcement, state transitions, and legality checks strictly inside the engine:

1. **Package & Engine Integration** — Python package layout, `astro-knights-engine` dependency, forced-step engine wrapper, and PR test CI.
2. **Serialized Decision Prompt Format** — Compact board snapshot (ordered discard piles + draw-deck sizes, boss/homeworld/player/market/turn-order state) and numbered legal action list with trivial choices pruned.
3. **Minimal Card-Text RAG** — Deterministic verbatim injection of card text, keyword rules, and active boss/hero/homeworld abilities from `GameState` catalogs for all cards currently in play/hand/market/boss zones.
4. **Structured Output & Pre-Masking Telemetry** — Constrained JSON output (`{"action_id": ..., "reasoning": "..."}`) with raw response logging *before* validation, retry, or fallback to measure pre-masking illegal-action rate.
5. **Fixed-Seed Evaluation Harness** — Reproducible market-seed benchmark comparing LLM agents against `RandomAgent` and `HeuristicAgent` across win rate, average turns to win/loss, remaining homeworld HP on wins, pre-masking illegal-action rate, and decision latency per turn.

See the repository's GitHub Issues for the full Phase 2 implementation plan and acceptance criteria.

## Development Setup

Python 3.10+ is required.

```bash
python3 -m venv .venv
source .venv/bin/activate

# Default install (pulls astro-knights-engine from GitHub):
python -m pip install -e ".[dev]"

# Or develop against a local sibling ../Astro-Knights-Engine checkout:
# (install .[dev] first so other dependencies are resolved, then override
# the engine package in editable mode)
python -m pip install -e ".[dev]"
python -m pip install --no-deps -e ../Astro-Knights-Engine
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

Run fixed-seed evaluation benchmarks:

```bash
# Compare RandomAgent and HeuristicAgent on the 20-seed dev suite
python scripts/run_eval.py --agent random,heuristic --seed-set dev --output-dir runs/dev-baselines

# Evaluate an OpenAI-compatible LLM agent against baselines on held-out eval seeds
python scripts/run_eval.py --agent random,heuristic,llm --model gpt-4o-mini --seed-set eval --output-dir runs/eval-gpt4o-mini
```
