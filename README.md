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
export OPENAI_API_KEY="sk-..."
python scripts/run_eval.py --agent random,heuristic,llm --model gpt-4o-mini --seed-set eval --output-dir runs/eval-gpt4o-mini

# Evaluate a local OpenAI-compatible endpoint (e.g. Ollama or vLLM) without an API key
python scripts/run_eval.py --agent llm --base-url http://localhost:11434/v1 \
  --model llama3.1 --allow-empty-api-key --seed-set smoke
```

## CLI Arguments (`scripts/run_eval.py`)

| Flag | Type / Values | Default | Description |
| --- | --- | --- | --- |
| `--agent` | `random`, `heuristic`, `llm` | `random,heuristic` | Agent(s) to evaluate. Repeatable or comma-separated (e.g. `--agent random --agent llm` or `--agent random,llm`). Duplicates are ignored. |
| `--seed-set` | `dev`, `eval`, `smoke` | `dev` | Named fixed seed suite (`v1`): `smoke` (5 seeds: `101–105`), `dev` (20 seeds: `101–120`), `eval` (50 seeds: `1001–1050`, disjoint from `dev`). Mutually exclusive with `--seeds`. |
| `--seeds` | comma-separated `int` | — | Explicit integer RNG seeds (e.g. `0,1,2,3`). Reports seed set label as `custom`. Mutually exclusive with `--seed-set`. |
| `--model` | `str` | env / required for `llm` | Model name for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_MODEL` and `OPENAI_MODEL`. |
| `--base-url` | `str` | env / `https://api.openai.com/v1` | OpenAI-compatible base URL for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_BASE_URL` and `OPENAI_BASE_URL`. |
| `--temperature` | `float` (`>= 0`) | env / `0.0` | Sampling temperature for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_TEMPERATURE`. |
| `--timeout` | `float` (`> 0`) | env / `60.0` | HTTP request timeout in seconds for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_TIMEOUT`. |
| `--max-tokens` | `int` (`> 0`) | env / unset | Optional `max_tokens` limit for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_MAX_TOKENS`. |
| `--max-retries` | `int` (`>= 0`) | `2` | Maximum corrective retries per decision for `--agent llm` before falling back to a safe legal action. |
| `--no-card-context` | flag | `False` | Disable verbatim card-text and rules RAG injection for `--agent llm` (ablation mode). |
| `--max-discard-cards` | `int` (`>= 1`) | unset | Optional cap on discard-pile entries included in the serialized prompt. |
| `--allow-empty-api-key` | flag | `False` | Allow an empty API key for local OpenAI-compatible endpoints (e.g. Ollama, vLLM). |
| `--output-dir` | path | unset | Directory to write `summary.json`, `games.jsonl`, and `turns.jsonl`. |
| `--max-steps` | `int` (`>= 0`) | `1000` | Maximum engine steps per game before marking it stalled. |
| `--no-verify-invariants` | flag | `False` | Skip per-step `check_state_invariants` and state immutability assertions. |

## Environment Variables

Used by `--agent llm` in `scripts/run_eval.py` (via `build_agent_factory()`) and by `OpenAICompatibleLLMClient.from_env()`:

| Variable | Fallback Variable | Type / Default | Description |
| --- | --- | --- | --- |
| `ASTRO_KNIGHTS_LLM_API_KEY` | `OPENAI_API_KEY` | `str` / required\* | Bearer API key sent in `Authorization: Bearer ...`. There is no CLI flag for setting an API key. |
| `ASTRO_KNIGHTS_LLM_BASE_URL` | `OPENAI_BASE_URL` | `str` / `https://api.openai.com/v1` | Base URL for the OpenAI-compatible endpoint. Requests are sent to `{base_url}/chat/completions`. |
| `ASTRO_KNIGHTS_LLM_MODEL` | `OPENAI_MODEL` | `str` / required† | Model identifier sent in the request payload. |
| `ASTRO_KNIGHTS_LLM_TEMPERATURE` | — | `float` / `0.0` | Sampling temperature (must be finite and `>= 0`). |
| `ASTRO_KNIGHTS_LLM_TIMEOUT` | — | `float` / `60.0` | HTTP request timeout in seconds (must be finite and `> 0`). |
| `ASTRO_KNIGHTS_LLM_MAX_TOKENS` | — | `int` / unset | Optional `max_tokens` limit (must be `> 0` when set); omitted from the payload if unset. |

\* Required unless `--allow-empty-api-key` (CLI) or `allow_empty_api_key=True` (`OpenAICompatibleLLMClient.from_env()`) is set.  
† Required unless `--model` (CLI) or `model` / `default_model` (Python API) is provided.

Precedence order: explicit CLI flags (or constructor/`build_agent_factory` arguments) > `ASTRO_KNIGHTS_LLM_*` > `OPENAI_*` > built-in defaults. Empty strings fall through to the next source.
