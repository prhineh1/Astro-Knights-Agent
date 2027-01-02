#!/usr/bin/env python3
"""CLI entrypoint for fixed-seed Astro Knights agent evaluations.

Examples:
    # Compare baseline bots on the 20-seed dev suite
    python scripts/run_eval.py --agent random,heuristic --seed-set dev --output-dir runs/dev-baselines

    # Evaluate an OpenAI-compatible LLM agent against baselines on held-out eval seeds
    python scripts/run_eval.py --agent random --agent heuristic --agent llm \
        --model gpt-4o-mini --seed-set eval --output-dir runs/eval-gpt4o-mini

    # Quick smoke run on explicit seeds
    python scripts/run_eval.py --agent heuristic --seeds 101,102,103 --max-steps 1000
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import hashlib
from pathlib import Path
import sys

from astro_knights_agent import (
    LLMAgent,
    SEED_SUITE_VERSION,
    SEED_SUITES,
    SUPPORTED_FEW_SHOT_MODES,
    SUPPORTED_RESPONSE_FORMATS,
    build_agent_factory,
    compare_agents,
    format_comparison_table,
    get_engine_info,
    load_few_shot_dataset,
    resolve_seeds,
    write_eval_artifacts,
)
from astro_knights_agent.llm_client import parse_extra_body_json

SUPPORTED_AGENTS = ("random", "heuristic", "llm")


def _parse_agent_list(raw_agents: Sequence[str] | None) -> list[str]:
    if not raw_agents:
        return ["random", "heuristic"]
    agents: list[str] = []
    seen: set[str] = set()
    for entry in raw_agents:
        for part in entry.split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in SUPPORTED_AGENTS:
                raise ValueError(
                    f"Unknown agent {name!r}. Supported: {', '.join(SUPPORTED_AGENTS)}"
                )
            if name not in seen:
                seen.add(name)
                agents.append(name)
    if not agents:
        raise ValueError("At least one agent must be specified.")
    return agents


def _parse_seed_list(raw_seeds: str) -> list[int]:
    parts = [p.strip() for p in raw_seeds.split(",") if p.strip()]
    if not parts:
        raise ValueError("--seeds must contain at least one integer seed.")
    parsed: list[int] = []
    for part in parts:
        try:
            parsed.append(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed in --seeds: {part!r}") from exc
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed-seed Astro Knights evaluations comparing RandomAgent, "
            "HeuristicAgent, and LLMAgent."
        )
    )
    parser.add_argument(
        "--agent",
        action="append",
        dest="agents",
        default=None,
        help=(
            "Agent to evaluate (random, heuristic, llm). May be repeated or "
            "comma-separated (e.g. --agent random,heuristic). Default: random,heuristic."
        ),
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seed-set",
        choices=sorted(SEED_SUITES),
        default=None,
        help=(
            f"Named fixed seed suite (version {SEED_SUITE_VERSION}). "
            "Default: dev."
        ),
    )
    seed_group.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated explicit integer RNG seeds (e.g. 0,1,2,3).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for --agent llm (overrides ASTRO_KNIGHTS_LLM_MODEL / OPENAI_MODEL).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL for --agent llm.",
    )
    temp_group = parser.add_mutually_exclusive_group()
    temp_group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for --agent llm.",
    )
    temp_group.add_argument(
        "--omit-temperature",
        action="store_true",
        help=(
            "Omit the temperature field from the request payload "
            "(for cloud reasoning models that reject temperature)."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP timeout in seconds for --agent llm.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens limit for --agent llm.",
    )
    parser.add_argument(
        "--response-format",
        choices=SUPPORTED_RESPONSE_FORMATS,
        default=None,
        help=(
            "Structured output mode for --agent llm "
            "(default: json_schema; overrides ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT)."
        ),
    )
    parser.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help=(
            "JSON object of extra request payload fields for --agent llm "
            "(e.g. '{\"reasoning_effort\": \"medium\", \"chat_template_kwargs\": "
            "{\"enable_thinking\": true}}'). Overrides ASTRO_KNIGHTS_LLM_EXTRA_BODY."
        ),
    )
    parser.add_argument(
        "--strip-markdown-fences",
        action="store_true",
        help=(
            "Opt-in recovery: accept valid JSON wrapped in a markdown code fence "
            "without retrying, while still recording strict pre-masking telemetry."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum corrective retries per decision for --agent llm (default: 2).",
    )
    parser.add_argument(
        "--no-card-context",
        action="store_true",
        help="Disable card-text/rules RAG injection for --agent llm (ablation mode).",
    )
    parser.add_argument(
        "--max-discard-cards",
        type=int,
        default=None,
        help="Optional cap on discard-pile entries shown in the prompt.",
    )
    parser.add_argument(
        "--few-shot",
        type=str,
        default=None,
        help=(
            "Path to a versioned few-shot JSON dataset (e.g. data/few_shot_v1.json) "
            "to inject as user/assistant prefix turns for --agent llm."
        ),
    )
    parser.add_argument(
        "--few-shot-mode",
        choices=SUPPORTED_FEW_SHOT_MODES,
        default=None,
        help=(
            "Selection mode for --few-shot: 'static' (all examples as a fixed prefix "
            "for KV-cache reuse, default when --few-shot is set) or 'phase' "
            "(filter by phase/pending kind). Requires --few-shot."
        ),
    )
    parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="Path to a UTF-8 text file overriding the default system prompt for --agent llm.",
    )
    parser.add_argument(
        "--allow-empty-api-key",
        action="store_true",
        help="Allow empty API key for local OpenAI-compatible endpoints (e.g. Ollama/vLLM).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write summary.json, games.jsonl, and turns.jsonl.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum engine steps per game before marking stalled (default: 1000).",
    )
    parser.add_argument(
        "--no-verify-invariants",
        action="store_true",
        help="Skip per-step check_state_invariants assertions.",
    )
    return parser


def _format_engine_header(engine: dict[str, object]) -> str:
    """Format the CLI engine provenance line without conflating installed and pinned refs."""

    def _short(ref: str) -> str:
        return ref[:12] if len(ref) > 12 else ref

    engine_ver = str(engine.get("version") or "unknown")
    installed_commit = engine.get("installed_commit")
    pinned_ref = engine.get("pinned_ref")
    editable = bool(engine.get("editable"))

    parts: list[str] = []
    if isinstance(installed_commit, str) and installed_commit:
        parts.append(f"commit {_short(installed_commit)}")
        if isinstance(pinned_ref, str) and pinned_ref and pinned_ref != installed_commit:
            parts.append(f"pinned {_short(pinned_ref)}")
        if editable:
            parts.append("editable")
    elif editable:
        parts.append("editable")
        if isinstance(pinned_ref, str) and pinned_ref:
            parts.append(f"pinned {_short(pinned_ref)}")
    elif isinstance(pinned_ref, str) and pinned_ref:
        parts.append(f"pinned {_short(pinned_ref)}")
    else:
        parts.append("unpinned")

    return f"Engine: astro-knights-engine {engine_ver} ({', '.join(parts)})"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {args.max_steps}")
        agent_names = _parse_agent_list(args.agents)
        explicit_seeds = (
            _parse_seed_list(args.seeds) if args.seeds is not None else None
        )
        seed_set_label, seeds = resolve_seeds(
            seed_set=args.seed_set,
            seeds=explicit_seeds,
        )

        parsed_extra_body = parse_extra_body_json(args.extra_body)
        resolved_omit_temperature = args.omit_temperature
        resolved_response_format = args.response_format
        resolved_extra_body = parsed_extra_body

        if args.few_shot is None:
            if args.few_shot_mode is not None:
                raise ValueError("--few-shot-mode requires --few-shot.")
            few_shot_dataset = None
            few_shot_mode = None
        else:
            few_shot_dataset = load_few_shot_dataset(args.few_shot)
            few_shot_mode = args.few_shot_mode or "static"

        custom_system_prompt: str | None = None
        system_prompt_id = "default"
        system_prompt_file: str | None = None
        if args.system_prompt_file is not None:
            sp_path = Path(args.system_prompt_file)
            custom_system_prompt = sp_path.read_text(encoding="utf-8")
            if not custom_system_prompt.strip():
                raise ValueError(
                    f"System prompt file {sp_path} must not be empty."
                )
            digest = hashlib.sha256(custom_system_prompt.encode("utf-8")).hexdigest()[:12]
            system_prompt_id = f"{sp_path.name}:{digest}"
            system_prompt_file = str(sp_path)

        agent_specs = []
        for agent_name in agent_names:
            spec = build_agent_factory(
                agent_name,
                model=args.model,
                base_url=args.base_url,
                temperature=args.temperature,
                omit_temperature=args.omit_temperature,
                timeout_s=args.timeout,
                max_tokens=args.max_tokens,
                response_format=args.response_format,
                extra_body=parsed_extra_body,
                max_retries=args.max_retries,
                include_card_context=not args.no_card_context,
                max_discard_cards=args.max_discard_cards,
                strip_markdown_fences=args.strip_markdown_fences,
                system_prompt=custom_system_prompt,
                few_shot=few_shot_dataset,
                few_shot_mode=few_shot_mode or "static",
                allow_empty_api_key=args.allow_empty_api_key,
            )
            agent_specs.append(spec)
            if agent_name == "llm":
                sample_agent = spec[1](0)
                if isinstance(sample_agent, LLMAgent):
                    llm_client = sample_agent.client
                    if hasattr(llm_client, "temperature"):
                        resolved_omit_temperature = llm_client.temperature is None
                    if hasattr(llm_client, "response_format"):
                        resolved_response_format = llm_client.response_format
                    if hasattr(llm_client, "extra_body"):
                        resolved_extra_body = (
                            copy.deepcopy(llm_client.extra_body)
                            if llm_client.extra_body
                            else None
                        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    metadata = {
        "include_card_context": not args.no_card_context,
        "max_discard_cards": args.max_discard_cards,
        "max_retries": args.max_retries,
        "max_steps": args.max_steps,
        "verify_invariants": not args.no_verify_invariants,
        "omit_temperature": resolved_omit_temperature,
        "response_format": resolved_response_format,
        "extra_body": resolved_extra_body,
        "strip_markdown_fences": args.strip_markdown_fences,
        "few_shot_id": few_shot_dataset.id if few_shot_dataset is not None else None,
        "few_shot_version": few_shot_dataset.version if few_shot_dataset is not None else None,
        "few_shot_count": len(few_shot_dataset.examples) if few_shot_dataset is not None else None,
        "few_shot_mode": few_shot_mode,
        "few_shot_path": str(args.few_shot) if args.few_shot is not None else None,
        "system_prompt_id": system_prompt_id,
        "system_prompt_file": system_prompt_file,
    }

    results = compare_agents(
        agent_specs,
        seeds,
        seed_set=seed_set_label,
        seed_suite_version=SEED_SUITE_VERSION,
        max_steps=args.max_steps,
        verify_invariants=not args.no_verify_invariants,
        metadata=metadata,
    )

    engine = get_engine_info()
    print(_format_engine_header(engine))
    print(
        f"Seed set: {seed_set_label} ({SEED_SUITE_VERSION}, {len(seeds)} seeds)"
    )
    print(format_comparison_table([r.summary for r in results]))

    if args.output_dir is not None:
        paths = write_eval_artifacts(results, args.output_dir)
        print("\nWrote artifacts:")
        for kind, path in paths.items():
            print(f"  - {kind}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
