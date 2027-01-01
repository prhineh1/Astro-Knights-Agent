#!/usr/bin/env python3
"""CLI entrypoint for deterministic replay and failure-mode diagnosis of Phase 2 runs.

Examples:
    # Summarize automated diagnostics across all lost games for an LLM agent
    python scripts/analyze_run.py --run-dir runs/smoke-gemini-helium --losses-only

    # Replay a specific lost seed and turn with full reconstructed board state & reasoning
    python scripts/analyze_run.py --run-dir runs/smoke-gemini-helium \
        --seed 101 --turn 12 --replay

    # Generate a starter diagnosis tag file for lost games, then summarize after editing
    python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o \
        --losses-only --tags-file runs/dev-gpt4o/diagnosis.json --init-tags
    python scripts/analyze_run.py --run-dir runs/dev-gpt4o --agent llm:gpt-4o \
        --losses-only --tags-file runs/dev-gpt4o/diagnosis.json

    # Compare losses against a HeuristicAgent reference run on the same seeds
    python scripts/analyze_run.py --run-dir runs/smoke-gemini-helium --losses-only \
        --compare-dir runs/dev-baselines --output-json runs/smoke-gemini-helium/analysis.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

from astro_knights_agent.replay_diagnosis import (
    DEFAULT_EARLY_TURN_CUTOFF,
    DIAGNOSIS_SCHEMA_VERSION,
    ReplayMismatchError,
    aggregate_diagnostics,
    compare_against_reference,
    compute_game_diagnostics,
    create_tag_template,
    format_diagnostics_report,
    format_replay_step,
    load_eval_run,
    load_tag_file,
    replay_game,
    summarize_tags,
    write_tag_file,
)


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
            "Deterministically replay Phase 2 evaluation trajectories and diagnose "
            "failure modes across lost games."
        )
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        type=str,
        help="Path to a Phase 2 evaluation directory containing summary.json, games.jsonl, and turns.jsonl.",
    )
    parser.add_argument(
        "--losses-only",
        action="store_true",
        help="Restrict replay, diagnostics, and tag template generation to lost games.",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        help="Filter to a single agent_name from games.jsonl / turns.jsonl.",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Filter to a single integer RNG seed.",
    )
    seed_group.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated list of integer RNG seeds to include.",
    )
    parser.add_argument(
        "--turn",
        type=int,
        default=None,
        help="Filter --replay output to a specific turn number.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default=None,
        help="Filter --replay output to a specific turn phase value (e.g. player_main, player_draw).",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Print reconstructed board state, ordered discard pile, legal actions, chosen action, and reasoning.",
    )
    parser.add_argument(
        "--max-discard-cards",
        type=int,
        default=None,
        help="Optional cap on discard-pile entries displayed during --replay.",
    )
    parser.add_argument(
        "--early-turn-cutoff",
        type=int,
        default=DEFAULT_EARLY_TURN_CUTOFF,
        help=(
            "Turn threshold for early-game economy vs. weapon acquisition metrics "
            f"(default: {DEFAULT_EARLY_TURN_CUTOFF})."
        ),
    )
    parser.add_argument(
        "--tags-file",
        type=str,
        default=None,
        help=(
            "Path to a diagnosis tag JSON file. Summarizes existing tags, or writes "
            "a starter template when combined with --init-tags."
        ),
    )
    parser.add_argument(
        "--init-tags",
        action="store_true",
        help="Generate a starter failure-mode tag template at --tags-file.",
    )
    parser.add_argument(
        "--overwrite-tags",
        action="store_true",
        help="Allow --init-tags to overwrite an existing --tags-file.",
    )
    parser.add_argument(
        "--compare-dir",
        type=str,
        default=None,
        help="Optional reference evaluation run directory (e.g. HeuristicAgent) for same-seed comparison.",
    )
    parser.add_argument(
        "--compare-agent",
        type=str,
        default=None,
        help="Agent name to select from --compare-dir (defaults to 'heuristic' if present).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write machine-readable JSON diagnostics, comparison, and tag summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.early_turn_cutoff < 1:
            raise ValueError(
                f"early_turn_cutoff must be >= 1, got {args.early_turn_cutoff}"
            )
        if args.max_discard_cards is not None and args.max_discard_cards < 1:
            raise ValueError(
                f"max_discard_cards must be >= 1, got {args.max_discard_cards}"
            )
        if args.init_tags and args.tags_file is None:
            raise ValueError("--init-tags requires --tags-file.")
        if args.overwrite_tags and not args.init_tags:
            raise ValueError("--overwrite-tags requires --init-tags.")

        selected_seeds: list[int] | None = None
        if args.seed is not None:
            selected_seeds = [args.seed]
        elif args.seeds is not None:
            selected_seeds = _parse_seed_list(args.seeds)

        eval_run = load_eval_run(args.run_dir)
        games = eval_run.filter_games(
            agent=args.agent,
            seeds=selected_seeds,
            losses_only=args.losses_only,
        )
        if not games:
            raise ValueError("No games matched the requested filters.")

        replays = [replay_game(game, eval_run.turns_for(game)) for game in games]
        game_diags = [
            compute_game_diagnostics(r, early_turn_cutoff=args.early_turn_cutoff)
            for r in replays
        ]
        agg = aggregate_diagnostics(game_diags)

        comparison: dict[str, Any] | None = None
        if args.compare_dir is not None:
            ref_run = load_eval_run(args.compare_dir)
            comparison = compare_against_reference(
                games,
                ref_run,
                ref_agent=args.compare_agent,
            )

        tag_summary: dict[str, Any] | None = None
        if args.tags_file is not None:
            tag_path = Path(args.tags_file)
            if args.init_tags:
                if tag_path.exists() and not args.overwrite_tags:
                    raise ValueError(
                        f"Tag file already exists: {tag_path}. "
                        "Pass --overwrite-tags to replace it."
                    )
                template = create_tag_template(game_diags, run_dir=args.run_dir)
                write_tag_file(template, tag_path)
                tag_summary = summarize_tags(template)
                print(
                    f"Wrote starter tag template with {len(template['entries'])} "
                    f"entry/entries to {tag_path}"
                )
            else:
                if not tag_path.exists():
                    raise ValueError(
                        f"Tag file not found: {tag_path}. "
                        "Pass --init-tags to generate a starter template."
                    )
                tag_data = load_tag_file(tag_path)
                allowed_keys = {(d.agent_name, d.seed) for d in game_diags}
                tag_summary = summarize_tags(tag_data, allowed_keys=allowed_keys)
    except (FileNotFoundError, NotADirectoryError, ReplayMismatchError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.replay:
        matched_steps = 0
        for replay in replays:
            for step in replay.steps:
                if args.turn is not None and step.turn != args.turn:
                    continue
                if args.phase is not None and step.phase != args.phase:
                    continue
                if matched_steps > 0:
                    print()
                print(
                    format_replay_step(
                        step,
                        max_discard_cards=args.max_discard_cards,
                    )
                )
                matched_steps += 1
        if matched_steps == 0:
            print("No decision steps matched the requested --turn / --phase filters.")
    else:
        print(
            format_diagnostics_report(
                game_diags,
                agg,
                comparison=comparison,
                tag_summary=tag_summary,
            )
        )

    if args.output_json is not None:
        payload: dict[str, Any] = {
            "schema_version": DIAGNOSIS_SCHEMA_VERSION,
            "run_dir": str(args.run_dir),
            "filters": {
                "agent": args.agent,
                "losses_only": args.losses_only,
                "seeds": selected_seeds,
            },
            "aggregate": agg.to_dict(),
            "games": [d.to_dict() for d in game_diags],
            "comparison": comparison,
            "tag_summary": tag_summary,
        }
        if args.replay:
            payload["replay_filters"] = {
                "turn": args.turn,
                "phase": args.phase,
            }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON analysis report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
