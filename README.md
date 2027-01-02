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
| `--temperature` | `float` (`>= 0`) | env / `0.0` | Sampling temperature for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_TEMPERATURE`. Mutually exclusive with `--omit-temperature`. |
| `--omit-temperature` | flag | `False` | Omit the `temperature` field from the request payload (for cloud reasoning models that reject `temperature`). Mutually exclusive with `--temperature`. |
| `--timeout` | `float` (`> 0`) | env / `60.0` | HTTP request timeout in seconds for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_TIMEOUT`. |
| `--max-tokens` | `int` (`> 0`) | env / unset | Optional `max_tokens` limit for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_MAX_TOKENS`. |
| `--response-format` | `json_schema`, `json_object`, `none` | env / `json_schema` | Structured output mode for `--agent llm`. Overrides `ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT`. |
| `--extra-body` | JSON object `str` | env / unset | Extra request payload fields for `--agent llm` (e.g. `{"reasoning_effort": "medium"}`). Overrides `ASTRO_KNIGHTS_LLM_EXTRA_BODY`. |
| `--strip-markdown-fences` | flag | `False` | Opt-in recovery: accept valid JSON wrapped in a markdown `json` fence without retrying, while still recording strict pre-masking telemetry. |
| `--max-retries` | `int` (`>= 0`) | `2` | Maximum corrective retries per decision for `--agent llm` before falling back to a safe legal action. |
| `--no-card-context` | flag | `False` | Disable verbatim card-text and rules RAG injection for `--agent llm` (ablation mode). |
| `--max-discard-cards` | `int` (`>= 1`) | unset | Optional cap on discard-pile entries included in the serialized prompt. |
| `--few-shot` | path | unset | Path to a versioned few-shot JSON dataset (e.g. `data/few_shot_v1.json`) injected as `user`/`assistant` prefix turns for `--agent llm`. |
| `--few-shot-mode` | `static`, `phase` | `static` (with `--few-shot`) | Few-shot selection mode: `static` sends all examples as a fixed KV-cacheable prefix; `phase` filters by current `phase` and `pending_kind`. Requires `--few-shot`. |
| `--system-prompt-file` | path | unset | Path to a UTF-8 text file overriding the default system prompt for `--agent llm`. |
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
| `ASTRO_KNIGHTS_LLM_TEMPERATURE` | — | `float` or `"none"` / `0.0` | Sampling temperature (must be finite and `>= 0`). Set to `"none"` to omit `temperature` from the request payload. |
| `ASTRO_KNIGHTS_LLM_TIMEOUT` | — | `float` / `60.0` | HTTP request timeout in seconds (must be finite and `> 0`). |
| `ASTRO_KNIGHTS_LLM_MAX_TOKENS` | — | `int` / unset | Optional `max_tokens` limit (must be `> 0` when set); omitted from the payload if unset. |
| `ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT` | — | `json_schema`, `json_object`, `none` / `json_schema` | Structured output mode sent in `response_format` (`none` omits the field). |
| `ASTRO_KNIGHTS_LLM_EXTRA_BODY` | — | JSON object `str` / unset | Extra provider-specific JSON object merged into the request payload (e.g. `reasoning_effort`, `max_completion_tokens`, `top_p`, `presence_penalty`, `chat_template_kwargs`). |

\* Required unless `--allow-empty-api-key` (CLI) or `allow_empty_api_key=True` (`OpenAICompatibleLLMClient.from_env()`) is set.  
† Required unless `--model` (CLI) or `model` / `default_model` (Python API) is provided.

Precedence order: explicit CLI flags (or constructor/`build_agent_factory` arguments) > `ASTRO_KNIGHTS_LLM_*` > `OPENAI_*` > built-in defaults. Empty strings fall through to the next source.

## Reasoning / Thinking Models

`OpenAICompatibleLLMClient`, `LLMAgent`, and the evaluation harness support both local (`llama-server` / vLLM) and hosted reasoning models:

- **Telemetry:** `message.reasoning_content` (falling back to `message.reasoning`) and `finish_reason` are captured on `LLMResponse`, `DecisionAttempt`, `DecisionTrace`, and `turns.jsonl`. `usage.completion_tokens_details.reasoning_tokens` is parsed into `TokenUsage` and aggregated in `TelemetrySummary.total_reasoning_tokens`.
- **Truncation handling:** When a reasoning model hits the token limit (`finish_reason="length"`) with `content: null`/missing/empty, it is logged as a model truncation (`initial_truncated=True`, `truncated_count`) instead of a transport `client_error`, included in `pre_masking_illegal_rate`, and retried with feedback to keep reasoning concise.
- **Payload options:**
  - `--omit-temperature` (or `ASTRO_KNIGHTS_LLM_TEMPERATURE=none`) omits `temperature` for cloud reasoning models that reject it.
  - `--response-format {json_schema,json_object,none}` (or `ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT`) relaxes strict schema enforcement when thinking mode conflicts with `json_schema`.
  - `--extra-body '<json>'` (or `ASTRO_KNIGHTS_LLM_EXTRA_BODY`) merges provider-specific fields such as `reasoning_effort`, `max_completion_tokens`, `top_p`, `presence_penalty`, or `chat_template_kwargs` into the request body.
  - `--strip-markdown-fences` opts into accepting valid JSON wrapped in a markdown code fence without spending a retry, while keeping strict pre-masking telemetry (`pre_masking_legal=False`, `json_parse_ok=False`, `fence_recovered=True`).

### Recommended Settings

- **Local `llama-server` / vLLM thinking models** (e.g., Qwen3.5/Qwen4/Gemma-4 thinking/DeepSeek-R1):
  - Launch `llama-server` with `--reasoning-format auto` or `--reasoning-format deepseek` (not `none`) so thinking traces are returned in `message.reasoning_content` rather than mixed into `message.content`.
  - Raise `--timeout` (e.g., `180`–`300`) and `--max-tokens` (or pass a server-side `--reasoning-budget`) to avoid mid-thought truncations.
  - Use a non-zero `--temperature` (e.g., `0.6`) and optional sampling hints via `--extra-body` (e.g., `top_p`, `presence_penalty`, `chat_template_kwargs`).
  - If thinking mode bypasses `json_schema` grammar enforcement, try `--response-format none` (or `json_object`) and `--strip-markdown-fences`.
  - Start with `--seed-set smoke` (5 seeds) before running `dev` or `eval`.

```bash
# Local llama-server thinking model smoke run
python scripts/run_eval.py --agent llm \
  --base-url http://localhost:8080/v1 --model qwen3-thinking --allow-empty-api-key \
  --temperature 0.6 --timeout 240 --max-tokens 4096 \
  --response-format none --strip-markdown-fences \
  --extra-body '{"top_p": 0.95, "chat_template_kwargs": {"enable_thinking": true}}' \
  --seed-set smoke --output-dir runs/smoke-qwen3-thinking

# Hosted reasoning API smoke run
python scripts/run_eval.py --agent llm --model o3-mini \
  --omit-temperature --timeout 180 --response-format json_schema \
  --extra-body '{"reasoning_effort": "medium", "max_completion_tokens": 4096}' \
  --seed-set smoke --output-dir runs/smoke-o3-mini
```

## Trajectory Replay & Failure-Mode Diagnosis (`scripts/analyze_run.py`)

`scripts/analyze_run.py` deterministically replays Phase 2 evaluation artifacts (`summary.json`, `games.jsonl`, `turns.jsonl`) from `build_initial_mvp_state(rng_seed=seed)` through `EngineAdapter`, verifying exact turn/phase/pending-resolution alignment, action legality, forced-action counts, and final outcomes without requiring `turns.jsonl` to persist full prompt text.

```bash
# Summarize automated diagnostic signals across all lost games
python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o --losses-only

# Replay a specific lost seed/turn/phase with full board state, discard order, legal actions, and reasoning
python scripts/analyze_run.py --run-dir runs/dev-gpt4o --seed 101 --turn 12 --phase player_draw --replay

# Generate a starter diagnosis tag template, edit tags/turning_point_steps/notes, then summarize
python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o \
  --losses-only --tags-file runs/dev-gpt4o/diagnosis.json --init-tags
python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o \
  --losses-only --tags-file runs/dev-gpt4o/diagnosis.json

# Compare losses against a HeuristicAgent reference run and export full JSON analysis
python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o --losses-only \
  --compare-dir runs/dev-baselines --output-json runs/dev-gpt4o/analysis.json
```

| Flag | Type / Values | Default | Description |
| --- | --- | --- | --- |
| `--run-dir` | path | required | Phase 2 evaluation directory containing `summary.json`, `games.jsonl`, and `turns.jsonl`. |
| `--losses-only` | flag | `False` | Restrict replay, diagnostics, and tag template generation to lost games. |
| `--agent` | `str` | all | Filter to a single `agent_name` from `games.jsonl` / `turns.jsonl`. |
| `--seed` / `--seeds` | `int` / CSV `int` | all | Filter to one seed or a comma-separated list of seeds (mutually exclusive). |
| `--turn` | `int` | all | Filter `--replay` output to a specific turn number. |
| `--phase` | `str` | all | Filter `--replay` output to a specific turn phase (e.g. `player_main`, `player_draw`). |
| `--replay` | flag | `False` | Print reconstructed hand, equipped weapons, play area, ordered discard pile, market row, numbered legal actions, chosen action, and logged `reasoning` / `reasoning_content`. |
| `--max-discard-cards` | `int` (`>= 1`) | unset | Optional cap on discard-pile entries displayed in `--replay` mode. |
| `--early-turn-cutoff` | `int` (`>= 1`) | `8` | Turn threshold for early-game economy vs. weapon acquisition metrics. |
| `--tags-file` | path | unset | Path to a `diagnosis.json` tag file. Summarizes existing tags, or writes a starter template with `--init-tags`. |
| `--init-tags` | flag | `False` | Write a starter failure-mode tag template to `--tags-file`. |
| `--overwrite-tags` | flag | `False` | Allow `--init-tags` to overwrite an existing `--tags-file`. |
| `--compare-dir` | path | unset | Reference evaluation run directory to highlight losses on seeds the reference agent (default: `heuristic`) wins. |
| `--compare-agent` | `str` | `heuristic` / first | Explicit `agent_name` to select from `--compare-dir`. |
| `--output-json` | path | unset | Write machine-readable aggregate diagnostics, per-game metrics, comparison, and tag summary as JSON. |

### Automated Diagnostic Signals & Canonical Tags

- **Over-buying damage vs. economy:** Early-game (`turns <= 8`) Fuel, Tech, Slot, and Weapon acquisitions, purchases by supply deck, overcharge counts, and unspent energy at the end of every main phase (including auto-advanced forced `end_main_phase` steps).
- **Missed combo / charge timing:** Main phases ended at Full Power without activating Silas's heal (when injured and not exhausted) or Ylong's `+3` attack (with a weapon equipped), Silas exhaustion turn, and unfired legal weapon attacks left at the end of Attack Phase.
- **Discard-order blindness & targeting:** Draw-phase `discard_played` / `discard_hand` ordering choices under the no-shuffle deck-flip rule (excluding `end_draw_phase` when checking nontrivial choices and only comparing `discard_hand` choices against cards actually discarded later in the same draw phase; tracking lower-cost-before-higher and starter-before-upgraded placements), plus boss damage dealt and Droid/Minion progression.
- **Canonical tags (`diagnosis.json`):** `discard_order_blindness`, `over_buying_damage_vs_economy`, `missed_combo_charge_timing`, `suboptimal_targeting`, and `other`, with `turning_point_steps` (`step_index` references), free-text `notes`, and read-only heuristic `auto_signals`.

## Few-Shot Tactical Trajectories (Step 3.2)

`data/few_shot_v1.json` stores 10 curated, schema-validated tactical turns targeting the top Step 3.1 failure modes (early Fuel/Weapon investment over empty slots, playing hand Fuel before spending energy, Silas Full Power heal timing vs. full HP/exhaustion, Ylong-boosted and lethal Droid targeting over Boss chipping, Boss `boss_or` slot-loss evaluation, and no-shuffle `player_draw` discard ordering) with varied `action_id` indices (`1..6`) to counter Choice-#1 positional bias.

Each example uses the exact `serialize_decision_prompt` user format and strict JSON assistant target (`{"action_id": <int>, "reasoning": "<str>"}`). Because each example embeds the full verbatim `Card & Rules Reference` block, prompt size is approximately ~83k chars (~21k tokens) in `static` mode and ~49k chars (~12.4k tokens) for `player_main` in `phase` mode (before the live turn prompt and output/reasoning tokens). When running local models on `llama-server` (e.g., `gemma-4-E2B_q4_0-it`), configure `-c >= 32768` for `static` mode, or use `--few-shot-mode phase` to reduce context usage. If `dev` runs hit latency or context pressure, consider evaluating a compact/deduplicated RAG variant.

In `phase` mode, `choose_damage_target` examples leave `phase: null` so both Droid-vs-Boss targeting demonstrations apply across `player_main` (Ylong/Tech damage) and `player_attack`. Note that non-pending `player_attack` turns and `player_main` pending resolutions other than `choose_damage_target` currently select zero examples in `phase` mode.

Few-shot metadata (`few_shot_id`, `few_shot_version`, `few_shot_count`, `few_shot_mode`, `few_shot_path`, `system_prompt_id`, `system_prompt_file`) is recorded in `summary.json` `metadata` for reproducible comparisons:

```bash
# Re-run dev suite with static KV-cached few-shot prefix
python scripts/run_eval.py --agent llm --model gemma-4-E2B_q4_0-it \
  --base-url http://localhost:8080/v1 --allow-empty-api-key \
  --few-shot data/few_shot_v1.json --few-shot-mode static \
  --seed-set dev --output-dir runs/dev-few-shot-v1-static

# Re-run dev suite with phase/pending-kind filtered few-shot injection
python scripts/run_eval.py --agent llm --model gemma-4-E2B_q4_0-it \
  --base-url http://localhost:8080/v1 --allow-empty-api-key \
  --few-shot data/few_shot_v1.json --few-shot-mode phase \
  --system-prompt-file path/to/system_prompt.txt \
  --seed-set dev --output-dir runs/dev-few-shot-v1-phase
```
