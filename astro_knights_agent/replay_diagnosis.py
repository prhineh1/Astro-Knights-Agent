"""Deterministic trajectory replay, failure-mode diagnostics, and tagging.

Reconstructs exact ``astro_knights_engine.GameState`` snapshots from Phase 2
evaluation artifacts (``summary.json``, ``games.jsonl``, ``turns.jsonl``) by
replaying logged ``chosen_action_id`` sequences through ``EngineAdapter`` from
``build_initial_mvp_state(rng_seed=seed)`` without requiring ``turns.jsonl`` to
store full prompt text.

Provides:
- Strict replay verification against turn, phase, pending resolution kind,
  legal action count, action legality, forced-action count, and final outcome.
- Human-readable turn/decision replay formatting showing hand, equipped
  weapons, play area, ordered discard pile, market row, numbered legal actions,
  chosen action, and logged ``reasoning`` / ``reasoning_content``.
- Automated per-game and run-level diagnostic signals aligned with the Phase 3
  target failure modes:
  - *Over-buying damage vs. economy*
  - *Missed combo / charge timing*
  - *Discard-order blindness & targeting*
- Structured failure-mode tagging (canonical tags, turning-point ``step_index``
  references, and notes) with starter-template generation and aggregation.
- Optional comparison against a reference run (e.g., ``HeuristicAgent``) on
  matching seeds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from astro_knights_engine import (
    Action,
    BossCardType,
    CardInstance,
    CardType,
    GameOutcome,
    GameState,
    TurnPhase,
)

from .engine_adapter import EngineAdapter
from .prompt_serializer import (
    PruneResult,
    prune_legal_actions,
    serialize_board_state,
)

DIAGNOSIS_SCHEMA_VERSION = "1"
DEFAULT_EARLY_TURN_CUTOFF = 8

CANONICAL_FAILURE_TAGS: tuple[str, ...] = (
    "discard_order_blindness",
    "over_buying_damage_vs_economy",
    "missed_combo_charge_timing",
    "suboptimal_targeting",
    "other",
)

_CANONICAL_TAG_SET: frozenset[str] = frozenset(CANONICAL_FAILURE_TAGS)

# Starter cards with zero market cost that are weaker than upgraded cards when
# placed first into the discard pile under the no-shuffle deck-flip rule.
STARTER_FILLER_CARD_IDS: frozenset[str] = frozenset({"power_core", "blaster"})


class ReplayMismatchError(ValueError):
    """Raised when a logged evaluation trace diverges from engine replay."""

    def __init__(
        self,
        message: str,
        *,
        seed: int,
        agent_name: str,
        step_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.seed = seed
        self.agent_name = agent_name
        self.step_index = step_index


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoadedEvalRun:
    """Evaluation run artifacts loaded from a Phase 2 ``--output-dir``."""

    run_dir: Path
    summary: dict[str, Any] | None
    games: tuple[dict[str, Any], ...]
    turns: tuple[dict[str, Any], ...]
    turns_by_game: dict[tuple[str, int], tuple[dict[str, Any], ...]]

    def filter_games(
        self,
        *,
        agent: str | None = None,
        seeds: Iterable[int] | None = None,
        losses_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Filter game records by agent name, seed set, and loss status."""
        seed_set = set(seeds) if seeds is not None else None
        selected: list[dict[str, Any]] = []
        for game in self.games:
            if agent is not None and game.get("agent_name") != agent:
                continue
            if seed_set is not None and int(game["seed"]) not in seed_set:
                continue
            if losses_only and bool(game.get("won")):
                continue
            selected.append(game)
        return selected

    def turns_for(self, game: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        """Return ordered turn trace records for ``game``."""
        key = (str(game["agent_name"]), int(game["seed"]))
        return self.turns_by_game.get(key, ())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object in {path}:{line_no}, got {type(parsed).__name__}"
                )
            records.append(parsed)
    return records


def load_eval_run(run_dir: str | Path) -> LoadedEvalRun:
    """Load ``summary.json`` (if present), ``games.jsonl``, and ``turns.jsonl``."""
    base = Path(run_dir)
    if not base.exists():
        raise FileNotFoundError(f"Run directory not found: {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"Run path is not a directory: {base}")

    summary_path = base / "summary.json"
    games_path = base / "games.jsonl"
    turns_path = base / "turns.jsonl"

    if not games_path.exists():
        raise FileNotFoundError(f"Missing games.jsonl in {base}")
    if not turns_path.exists():
        raise FileNotFoundError(f"Missing turns.jsonl in {base}")

    summary: dict[str, Any] | None = None
    if summary_path.exists():
        raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(raw_summary, dict):
            raise ValueError(f"Expected JSON object in {summary_path}")
        summary = raw_summary

    games = tuple(_read_jsonl(games_path))
    turns = tuple(_read_jsonl(turns_path))

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rec in turns:
        key = (str(rec["agent_name"]), int(rec["seed"]))
        grouped.setdefault(key, []).append(rec)

    turns_by_game: dict[tuple[str, int], tuple[dict[str, Any], ...]] = {
        key: tuple(sorted(recs, key=lambda r: int(r["step_index"])))
        for key, recs in grouped.items()
    }

    return LoadedEvalRun(
        run_dir=base,
        summary=summary,
        games=games,
        turns=turns,
        turns_by_game=turns_by_game,
    )


# ---------------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnProgressionPoint:
    """Per-turn snapshot tracking droid/minion pressure vs. boss/homeworld HP."""

    turn: int
    boss_health: int
    boss_level: int
    droid_count: int
    minion_count: int
    homeworld_health: int
    player_health: int
    player_exhausted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "boss_health": self.boss_health,
            "boss_level": self.boss_level,
            "droid_count": self.droid_count,
            "minion_count": self.minion_count,
            "homeworld_health": self.homeworld_health,
            "player_health": self.player_health,
            "player_exhausted": self.player_exhausted,
        }


@dataclass(frozen=True, slots=True)
class ReplayStep:
    """One reconstructed decision point from deterministic trajectory replay."""

    seed: int
    agent_name: str
    step_index: int
    turn: int
    phase: str
    pending_kind: str | None
    state: GameState
    legal_actions: tuple[Action, ...]
    pruned: PruneResult
    chosen_action_id: str
    chosen_action_label: str | None
    chosen_action_number: int | None
    reasoning: str | None
    reasoning_content: str | None
    finish_reason: str | None
    used_fallback: bool
    retry_count: int
    pre_masking_legal: bool | None
    trace: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Complete deterministically replayed game trajectory."""

    seed: int
    agent_name: str
    outcome: str
    won: bool
    turns: int
    forced_actions: int
    agent_decisions: int
    initial_state: GameState
    final_state: GameState
    steps: tuple[ReplayStep, ...]
    silas_exhausted_turn: int | None
    turn_progression: tuple[TurnProgressionPoint, ...]
    forced_main_phases_ended: int = 0
    forced_wasted_energy: int = 0
    forced_max_wasted_energy: int = 0
    forced_attack_phases_ended: int = 0


def _droid_count(state: GameState) -> int:
    return sum(
        1 for m in state.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID
    )


def _snapshot_turn(state: GameState) -> TurnProgressionPoint:
    player = state.players[0]
    return TurnProgressionPoint(
        turn=state.turn_number,
        boss_health=state.boss.health,
        boss_level=state.boss.level,
        droid_count=_droid_count(state),
        minion_count=len(state.boss.minions_in_play),
        homeworld_health=state.homeworld.health,
        player_health=player.health,
        player_exhausted=player.is_exhausted,
    )


def _resolve_pruned_action_number(pruned: PruneResult, action_id: str) -> int | None:
    direct = pruned.action_id_to_number.get(action_id)
    if direct is not None:
        return direct
    for item in pruned.kept:
        if action_id in item.equivalent_action_ids:
            return item.number
    return None


def _game_completed_cleanly(game_record: dict[str, Any]) -> bool:
    return (
        not bool(game_record.get("stalled"))
        and game_record.get("error") is None
        and int(game_record.get("invariant_violations", 0) or 0) == 0
    )


def replay_game(
    game_record: dict[str, Any],
    turn_records: Sequence[dict[str, Any]],
    *,
    adapter: EngineAdapter | None = None,
) -> ReplayResult:
    """Replay one logged game deterministically through ``EngineAdapter``.

    Verifies exact alignment of turn number, phase, pending resolution kind,
    legal action count, chosen action legality, forced-action count, and final
    outcome. Raises ``ReplayMismatchError`` on any divergence.
    """
    seed = int(game_record["seed"])
    agent_name = str(game_record["agent_name"])
    runner = adapter if adapter is not None else EngineAdapter()
    ordered_turns = sorted(turn_records, key=lambda r: int(r["step_index"]))

    initial_state = runner.initial_state(rng_seed=seed)
    state = initial_state
    forced_actions = 0
    forced_main_phases_ended = 0
    forced_wasted_energy = 0
    forced_max_wasted_energy = 0
    forced_attack_phases_ended = 0
    consecutive_forced = 0
    silas_exhausted_turn: int | None = (
        state.turn_number if state.players[0].is_exhausted else None
    )
    progression: dict[int, TurnProgressionPoint] = {
        state.turn_number: _snapshot_turn(state)
    }
    steps: list[ReplayStep] = []

    def _track_state(current: GameState) -> None:
        nonlocal silas_exhausted_turn
        if silas_exhausted_turn is None and current.players[0].is_exhausted:
            silas_exhausted_turn = current.turn_number
        progression[current.turn_number] = _snapshot_turn(current)

    def _track_forced_step(current: GameState, action_id: str) -> None:
        nonlocal forced_main_phases_ended, forced_wasted_energy, forced_max_wasted_energy, forced_attack_phases_ended
        if action_id == "end_main_phase" and current.phase == TurnPhase.PLAYER_MAIN:
            forced_main_phases_ended += 1
            wasted = current.players[0].energy
            forced_wasted_energy += wasted
            if wasted > forced_max_wasted_energy:
                forced_max_wasted_energy = wasted
        elif action_id == "end_attack_phase" and current.phase == TurnPhase.PLAYER_ATTACK:
            forced_attack_phases_ended += 1

    for expected_idx, record in enumerate(ordered_turns):
        rec_step_idx = int(record["step_index"])
        if rec_step_idx != expected_idx:
            raise ReplayMismatchError(
                f"Non-contiguous step_index for seed={seed} agent={agent_name!r}: "
                f"expected {expected_idx}, got {rec_step_idx}",
                seed=seed,
                agent_name=agent_name,
                step_index=rec_step_idx,
            )

        # Advance forced steps identically to eval_harness._run_single_game.
        while state.outcome == GameOutcome.IN_PROGRESS:
            legal = runner.legal_actions(state)
            if not legal:
                raise ReplayMismatchError(
                    f"No legal actions during replay for seed={seed} agent={agent_name!r} "
                    f"before step {expected_idx} at phase={state.phase.value!r}",
                    seed=seed,
                    agent_name=agent_name,
                    step_index=expected_idx,
                )
            if not runner.is_forced_step(state, legal):
                break
            if consecutive_forced >= runner.max_forced_steps:
                raise RuntimeError(
                    f"Exceeded max_forced_steps={runner.max_forced_steps} "
                    f"at phase={state.phase.value!r}"
                )
            _track_forced_step(state, legal[0].action_id)
            state = runner.step(state, legal[0].action_id)
            forced_actions += 1
            consecutive_forced += 1
            _track_state(state)

        consecutive_forced = 0

        if state.outcome != GameOutcome.IN_PROGRESS:
            raise ReplayMismatchError(
                f"Trace has extra step {expected_idx} after game ended "
                f"(outcome={state.outcome.value!r}) for seed={seed} agent={agent_name!r}",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )

        legal = runner.legal_actions(state)
        actual_turn = state.turn_number
        actual_phase = state.phase.value
        actual_pending = (
            state.pending_resolution.kind
            if state.pending_resolution is not None
            else None
        )

        expected_turn = int(record["turn"])
        expected_phase = str(record["phase"])
        expected_pending = record.get("pending_kind")

        if actual_turn != expected_turn:
            raise ReplayMismatchError(
                f"Turn mismatch at seed={seed} agent={agent_name!r} step={expected_idx}: "
                f"engine turn={actual_turn}, trace turn={expected_turn}",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )
        if actual_phase != expected_phase:
            raise ReplayMismatchError(
                f"Phase mismatch at seed={seed} agent={agent_name!r} step={expected_idx}: "
                f"engine phase={actual_phase!r}, trace phase={expected_phase!r}",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )
        if actual_pending != expected_pending:
            raise ReplayMismatchError(
                f"Pending resolution mismatch at seed={seed} agent={agent_name!r} "
                f"step={expected_idx}: engine pending={actual_pending!r}, "
                f"trace pending={expected_pending!r}",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )

        rec_legal_count = record.get("legal_action_count")
        if rec_legal_count is not None and int(rec_legal_count) != len(legal):
            raise ReplayMismatchError(
                f"Legal action count mismatch at seed={seed} agent={agent_name!r} "
                f"step={expected_idx}: engine has {len(legal)}, trace logged {rec_legal_count}",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )

        chosen_action_id = str(record["chosen_action_id"])
        legal_by_id = {a.action_id: a for a in legal}
        chosen_action = legal_by_id.get(chosen_action_id)
        if chosen_action is None:
            raise ReplayMismatchError(
                f"Illegal logged action at seed={seed} agent={agent_name!r} "
                f"step={expected_idx} (turn={actual_turn}, phase={actual_phase!r}): "
                f"{chosen_action_id!r} not in legal actions",
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
            )

        pruned = prune_legal_actions(state, legal)
        chosen_number = _resolve_pruned_action_number(pruned, chosen_action_id)
        if chosen_number is None and record.get("chosen_action_number") is not None:
            chosen_number = int(record["chosen_action_number"])

        steps.append(
            ReplayStep(
                seed=seed,
                agent_name=agent_name,
                step_index=expected_idx,
                turn=actual_turn,
                phase=actual_phase,
                pending_kind=actual_pending,
                state=state,
                legal_actions=tuple(legal),
                pruned=pruned,
                chosen_action_id=chosen_action_id,
                chosen_action_label=(
                    record.get("chosen_action_label") or chosen_action.label
                ),
                chosen_action_number=chosen_number,
                reasoning=record.get("reasoning"),
                reasoning_content=record.get("reasoning_content"),
                finish_reason=record.get("finish_reason"),
                used_fallback=bool(record.get("used_fallback", False)),
                retry_count=int(record.get("retry_count", 0) or 0),
                pre_masking_legal=record.get("pre_masking_legal"),
                trace=dict(record),
            )
        )

        state = runner.step(state, chosen_action_id)
        _track_state(state)

    clean = _game_completed_cleanly(game_record)
    if clean:
        while state.outcome == GameOutcome.IN_PROGRESS:
            legal = runner.legal_actions(state)
            if not legal or not runner.is_forced_step(state, legal):
                raise ReplayMismatchError(
                    f"Trace ended early before terminal state at seed={seed} "
                    f"agent={agent_name!r} (turn={state.turn_number}, "
                    f"phase={state.phase.value!r}, legal={len(legal)})",
                    seed=seed,
                    agent_name=agent_name,
                    step_index=len(steps),
                )
            if consecutive_forced >= runner.max_forced_steps:
                raise RuntimeError(
                    f"Exceeded max_forced_steps={runner.max_forced_steps} "
                    f"at phase={state.phase.value!r}"
                )
            _track_forced_step(state, legal[0].action_id)
            state = runner.step(state, legal[0].action_id)
            forced_actions += 1
            consecutive_forced += 1
            _track_state(state)

        expected_outcome = game_record.get("outcome")
        if expected_outcome is not None and state.outcome.value != expected_outcome:
            raise ReplayMismatchError(
                f"Outcome mismatch for seed={seed} agent={agent_name!r}: "
                f"engine outcome={state.outcome.value!r}, games.jsonl={expected_outcome!r}",
                seed=seed,
                agent_name=agent_name,
            )

        expected_turns = game_record.get("turns")
        if expected_turns is not None and state.turn_number != int(expected_turns):
            raise ReplayMismatchError(
                f"Final turn mismatch for seed={seed} agent={agent_name!r}: "
                f"engine turns={state.turn_number}, games.jsonl={expected_turns}",
                seed=seed,
                agent_name=agent_name,
            )

        expected_forced = game_record.get("forced_actions")
        if expected_forced is not None and forced_actions != int(expected_forced):
            raise ReplayMismatchError(
                f"Forced action count mismatch for seed={seed} agent={agent_name!r}: "
                f"engine forced_actions={forced_actions}, games.jsonl={expected_forced}",
                seed=seed,
                agent_name=agent_name,
            )

    expected_decisions = game_record.get("agent_decisions")
    if expected_decisions is not None and len(steps) != int(expected_decisions):
        raise ReplayMismatchError(
            f"Decision count mismatch for seed={seed} agent={agent_name!r}: "
            f"replayed {len(steps)}, games.jsonl={expected_decisions}",
            seed=seed,
            agent_name=agent_name,
        )

    won = clean and state.outcome == GameOutcome.VICTORY
    sorted_progression = tuple(progression[t] for t in sorted(progression))

    return ReplayResult(
        seed=seed,
        agent_name=agent_name,
        outcome=state.outcome.value,
        won=won,
        turns=state.turn_number,
        forced_actions=forced_actions,
        agent_decisions=len(steps),
        initial_state=initial_state,
        final_state=state,
        steps=tuple(steps),
        silas_exhausted_turn=silas_exhausted_turn,
        turn_progression=sorted_progression,
        forced_main_phases_ended=forced_main_phases_ended,
        forced_wasted_energy=forced_wasted_energy,
        forced_max_wasted_energy=forced_max_wasted_energy,
        forced_attack_phases_ended=forced_attack_phases_ended,
    )


def format_replay_step(
    step: ReplayStep,
    *,
    include_board: bool = True,
    max_discard_cards: int | None = None,
) -> str:
    """Format one replayed decision point with board state, actions, and reasoning."""
    pending_suffix = f" | pending={step.pending_kind}" if step.pending_kind else ""
    lines = [
        (
            f"=== Seed {step.seed} | {step.agent_name} | Step {step.step_index} | "
            f"Turn {step.turn} | Phase {step.phase}{pending_suffix} ==="
        )
    ]

    if include_board:
        lines.append(
            serialize_board_state(step.state, max_discard_cards=max_discard_cards)
        )
        lines.append("")

    action_lines = [f"Legal Actions (choose 1..{len(step.pruned.kept)}):"]
    for item in step.pruned.kept:
        action_lines.append(f"  {item.number}. {item.label}")
    lines.append("\n".join(action_lines))

    flags: list[str] = []
    if step.used_fallback:
        flags.append("fallback")
    if step.retry_count > 0:
        flags.append(f"retries={step.retry_count}")
    if step.pre_masking_legal is False:
        flags.append("pre_masking_illegal")
    if step.finish_reason and step.finish_reason != "stop":
        flags.append(f"finish_reason={step.finish_reason}")
    flag_str = f" [{', '.join(flags)}]" if flags else ""

    num_str = f"#{step.chosen_action_number} " if step.chosen_action_number is not None else ""
    label_str = step.chosen_action_label or step.chosen_action_id
    lines.append(f"Chosen: {num_str}{label_str} ({step.chosen_action_id}){flag_str}")

    if step.reasoning:
        lines.append(f"Reasoning: {step.reasoning}")
    if step.reasoning_content:
        lines.append(f"Reasoning Content: {step.reasoning_content}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Automated diagnostic signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GameDiagnostics:
    """Per-game automated diagnostic indicators for Phase 3 failure triage."""

    seed: int
    agent_name: str
    outcome: str
    won: bool
    turns: int
    agent_decisions: int
    forced_actions: int
    # Over-buying damage vs. economy
    early_turn_cutoff: int
    early_fuel_acquisitions: int
    early_tech_acquisitions: int
    early_weapon_acquisitions: int
    early_slot_gains: int
    early_power_ups: int
    early_economy_vs_weapon_ratio: float | None
    total_fuel_acquisitions: int
    total_tech_acquisitions: int
    total_weapon_acquisitions: int
    total_slot_gains: int
    total_power_ups: int
    total_overcharges: int
    purchases_by_deck: dict[str, int]
    main_phases_ended: int
    total_wasted_energy: int
    avg_wasted_energy_per_main_phase: float
    max_wasted_energy: int
    # Missed combo / charge timing
    silas_full_power_decisions_skipped: int
    silas_ability_activations: int
    silas_exhausted_turn: int | None
    ylong_full_power_decisions_skipped: int
    ylong_ability_activations: int
    attack_phases_ended: int
    end_attack_with_unfired_weapons_count: int
    unfired_weapons_left_total: int
    # Discard-order blindness & targeting
    draw_discard_decisions: int
    draw_discard_nontrivial_choices: int
    draw_discard_lower_cost_before_higher_count: int
    draw_discard_starter_before_upgraded_count: int
    draw_discard_by_card_type: dict[str, int]
    initial_boss_health: int
    final_boss_health: int
    boss_damage_dealt: int
    final_boss_level: int
    max_droid_count: int
    final_droid_count: int
    avg_droid_count: float
    max_minion_count: int
    turn_reached_4_droids: int | None
    turn_progression: tuple[TurnProgressionPoint, ...]
    # Review hints (not ground-truth tags)
    suggested_tags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "agent_name": self.agent_name,
            "outcome": self.outcome,
            "won": self.won,
            "turns": self.turns,
            "agent_decisions": self.agent_decisions,
            "forced_actions": self.forced_actions,
            "early_turn_cutoff": self.early_turn_cutoff,
            "early_fuel_acquisitions": self.early_fuel_acquisitions,
            "early_tech_acquisitions": self.early_tech_acquisitions,
            "early_weapon_acquisitions": self.early_weapon_acquisitions,
            "early_slot_gains": self.early_slot_gains,
            "early_power_ups": self.early_power_ups,
            "early_economy_vs_weapon_ratio": self.early_economy_vs_weapon_ratio,
            "total_fuel_acquisitions": self.total_fuel_acquisitions,
            "total_tech_acquisitions": self.total_tech_acquisitions,
            "total_weapon_acquisitions": self.total_weapon_acquisitions,
            "total_slot_gains": self.total_slot_gains,
            "total_power_ups": self.total_power_ups,
            "total_overcharges": self.total_overcharges,
            "purchases_by_deck": dict(self.purchases_by_deck),
            "main_phases_ended": self.main_phases_ended,
            "total_wasted_energy": self.total_wasted_energy,
            "avg_wasted_energy_per_main_phase": self.avg_wasted_energy_per_main_phase,
            "max_wasted_energy": self.max_wasted_energy,
            "silas_full_power_decisions_skipped": self.silas_full_power_decisions_skipped,
            "silas_ability_activations": self.silas_ability_activations,
            "silas_exhausted_turn": self.silas_exhausted_turn,
            "ylong_full_power_decisions_skipped": self.ylong_full_power_decisions_skipped,
            "ylong_ability_activations": self.ylong_ability_activations,
            "attack_phases_ended": self.attack_phases_ended,
            "end_attack_with_unfired_weapons_count": (
                self.end_attack_with_unfired_weapons_count
            ),
            "unfired_weapons_left_total": self.unfired_weapons_left_total,
            "draw_discard_decisions": self.draw_discard_decisions,
            "draw_discard_nontrivial_choices": self.draw_discard_nontrivial_choices,
            "draw_discard_lower_cost_before_higher_count": (
                self.draw_discard_lower_cost_before_higher_count
            ),
            "draw_discard_starter_before_upgraded_count": (
                self.draw_discard_starter_before_upgraded_count
            ),
            "draw_discard_by_card_type": dict(self.draw_discard_by_card_type),
            "initial_boss_health": self.initial_boss_health,
            "final_boss_health": self.final_boss_health,
            "boss_damage_dealt": self.boss_damage_dealt,
            "final_boss_level": self.final_boss_level,
            "max_droid_count": self.max_droid_count,
            "final_droid_count": self.final_droid_count,
            "avg_droid_count": self.avg_droid_count,
            "max_minion_count": self.max_minion_count,
            "turn_reached_4_droids": self.turn_reached_4_droids,
            "turn_progression": [p.to_dict() for p in self.turn_progression],
            "suggested_tags": list(self.suggested_tags),
        }


@dataclass(frozen=True, slots=True)
class AggregateDiagnostics:
    """Run-level aggregate diagnostic metrics across analyzed games."""

    num_games: int
    num_wins: int
    num_losses: int
    win_rate: float
    early_turn_cutoff: int
    avg_early_fuel_acquisitions: float
    avg_early_tech_acquisitions: float
    avg_early_weapon_acquisitions: float
    avg_early_slot_gains: float
    avg_early_power_ups: float
    purchases_by_deck: dict[str, int]
    total_overcharges: int
    total_main_phases_ended: int
    total_wasted_energy: int
    avg_wasted_energy_per_main_phase: float
    total_silas_full_power_skipped: int
    total_silas_activations: int
    silas_exhausted_games: int
    avg_silas_exhausted_turn: float | None
    total_ylong_full_power_skipped: int
    total_ylong_activations: int
    total_end_attack_with_unfired_weapons: int
    total_unfired_weapons_left: int
    total_draw_discard_decisions: int
    total_draw_discard_nontrivial_choices: int
    total_draw_discard_lower_cost_before_higher: int
    total_draw_discard_starter_before_upgraded: int
    draw_discard_by_card_type: dict[str, int]
    avg_boss_damage_dealt: float
    avg_final_boss_health: float
    avg_max_droid_count: float
    avg_final_droid_count: float
    games_reached_4_droids: int
    auto_signal_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_games": self.num_games,
            "num_wins": self.num_wins,
            "num_losses": self.num_losses,
            "win_rate": self.win_rate,
            "early_turn_cutoff": self.early_turn_cutoff,
            "avg_early_fuel_acquisitions": self.avg_early_fuel_acquisitions,
            "avg_early_tech_acquisitions": self.avg_early_tech_acquisitions,
            "avg_early_weapon_acquisitions": self.avg_early_weapon_acquisitions,
            "avg_early_slot_gains": self.avg_early_slot_gains,
            "avg_early_power_ups": self.avg_early_power_ups,
            "purchases_by_deck": dict(self.purchases_by_deck),
            "total_overcharges": self.total_overcharges,
            "total_main_phases_ended": self.total_main_phases_ended,
            "total_wasted_energy": self.total_wasted_energy,
            "avg_wasted_energy_per_main_phase": self.avg_wasted_energy_per_main_phase,
            "total_silas_full_power_skipped": self.total_silas_full_power_skipped,
            "total_silas_activations": self.total_silas_activations,
            "silas_exhausted_games": self.silas_exhausted_games,
            "avg_silas_exhausted_turn": self.avg_silas_exhausted_turn,
            "total_ylong_full_power_skipped": self.total_ylong_full_power_skipped,
            "total_ylong_activations": self.total_ylong_activations,
            "total_end_attack_with_unfired_weapons": (
                self.total_end_attack_with_unfired_weapons
            ),
            "total_unfired_weapons_left": self.total_unfired_weapons_left,
            "total_draw_discard_decisions": self.total_draw_discard_decisions,
            "total_draw_discard_nontrivial_choices": (
                self.total_draw_discard_nontrivial_choices
            ),
            "total_draw_discard_lower_cost_before_higher": (
                self.total_draw_discard_lower_cost_before_higher
            ),
            "total_draw_discard_starter_before_upgraded": (
                self.total_draw_discard_starter_before_upgraded
            ),
            "draw_discard_by_card_type": dict(self.draw_discard_by_card_type),
            "avg_boss_damage_dealt": self.avg_boss_damage_dealt,
            "avg_final_boss_health": self.avg_final_boss_health,
            "avg_max_droid_count": self.avg_max_droid_count,
            "avg_final_droid_count": self.avg_final_droid_count,
            "games_reached_4_droids": self.games_reached_4_droids,
            "auto_signal_counts": dict(self.auto_signal_counts),
        }


def _find_supply_top_card(state: GameState, deck_id: str) -> CardInstance | None:
    for deck in state.market_row.supply_decks:
        if deck.deck_id.value == deck_id:
            return deck.top_card
    return None


def _player_card_by_instance_id(state: GameState) -> dict[str, CardInstance]:
    player = state.players[0]
    cards: dict[str, CardInstance] = {}
    for zone in (player.hand, player.play_area, player.equipped_weapons, player.discard_pile):
        for card in zone:
            cards[card.instance_id] = card
    return cards


def _infer_suggested_tags(
    *,
    early_fuel: int,
    early_tech: int,
    early_weapon: int,
    early_slot: int,
    avg_wasted_energy: float,
    silas_skipped: int,
    ylong_skipped: int,
    end_attack_unfired_count: int,
    starter_before_upgraded: int,
    boss_damage_dealt: int,
    final_droid_count: int,
) -> tuple[str, ...]:
    tags: list[str] = []
    early_economy = early_fuel + early_tech + early_slot
    if (early_weapon >= 2 and early_weapon > early_economy) or avg_wasted_energy >= 2.0:
        tags.append("over_buying_damage_vs_economy")
    if silas_skipped >= 3 or ylong_skipped >= 3 or end_attack_unfired_count >= 1:
        tags.append("missed_combo_charge_timing")
    if starter_before_upgraded >= 2:
        tags.append("discard_order_blindness")
    if final_droid_count >= 5 and boss_damage_dealt < 20:
        tags.append("suboptimal_targeting")
    return tuple(tags)


def compute_game_diagnostics(
    replay: ReplayResult,
    *,
    early_turn_cutoff: int = DEFAULT_EARLY_TURN_CUTOFF,
) -> GameDiagnostics:
    """Compute automated diagnostic indicators from a replayed trajectory."""
    early_fuel = 0
    early_tech = 0
    early_weapon = 0
    early_slot = 0
    early_power = 0
    total_fuel = 0
    total_tech = 0
    total_weapon = 0
    total_slot = 0
    total_power = 0
    total_overcharges = 0
    purchases_by_deck: Counter[str] = Counter()

    main_phases_ended = replay.forced_main_phases_ended
    total_wasted_energy = replay.forced_wasted_energy
    max_wasted_energy = replay.forced_max_wasted_energy

    silas_skipped = 0
    silas_activations = 0
    ylong_skipped = 0
    ylong_activations = 0
    attack_phases_ended = replay.forced_attack_phases_ended
    end_attack_with_unfired = 0
    unfired_weapons_total = 0

    draw_discard_decisions = 0
    draw_discard_nontrivial = 0
    draw_discard_lower_before_higher = 0
    draw_discard_starter_before_upgraded = 0
    draw_discard_by_type: Counter[str] = Counter()

    steps = replay.steps
    # Precompute, for each step index inside a PLAYER_DRAW segment, the set of
    # hand card instance_ids actually discarded via discard_hand: later in the
    # same draw phase so keeping strong cards in hand is not flagged as a
    # discard-order mistake.
    later_discarded_hand_by_idx: list[set[str]] = [set() for _ in steps]
    seg_idx = 0
    while seg_idx < len(steps):
        if steps[seg_idx].state.phase != TurnPhase.PLAYER_DRAW:
            seg_idx += 1
            continue
        seg_turn = steps[seg_idx].turn
        seg_start = seg_idx
        while (
            seg_idx < len(steps)
            and steps[seg_idx].state.phase == TurnPhase.PLAYER_DRAW
            and steps[seg_idx].turn == seg_turn
        ):
            seg_idx += 1
        seen_later: set[str] = set()
        for pos in range(seg_idx - 1, seg_start - 1, -1):
            later_discarded_hand_by_idx[pos] = set(seen_later)
            s = steps[pos]
            if (
                s.state.pending_resolution is None
                and s.chosen_action_id.startswith("discard_hand:")
            ):
                seen_later.add(s.chosen_action_id.split(":", 1)[1])

    for step_pos, step in enumerate(steps):
        state = step.state
        player = state.players[0]
        hw = state.homeworld
        aid = step.chosen_action_id
        legal_ids = {a.action_id for a in step.legal_actions}
        is_early = step.turn <= early_turn_cutoff

        # Acquisitions & economy
        if aid.startswith(("buy_supply:", "overcharge:", "gain_weapon:")):
            prefix, deck_id = aid.split(":", 1)
            if prefix == "overcharge":
                total_overcharges += 1
            purchases_by_deck[deck_id] += 1
            top_card = _find_supply_top_card(state, deck_id)
            if top_card is not None:
                if top_card.card_type == CardType.FUEL:
                    total_fuel += 1
                    if is_early:
                        early_fuel += 1
                elif top_card.card_type == CardType.TECH:
                    total_tech += 1
                    if is_early:
                        early_tech += 1
                elif top_card.card_type == CardType.WEAPON:
                    total_weapon += 1
                    if is_early:
                        early_weapon += 1
        elif aid == "gain_slot":
            total_slot += 1
            if is_early:
                early_slot += 1
        elif aid == "power_up":
            total_power += 1
            if is_early:
                early_power += 1

        # Wasted energy at end of main phase
        if aid == "end_main_phase" and state.phase == TurnPhase.PLAYER_MAIN:
            main_phases_ended += 1
            wasted = player.energy
            total_wasted_energy += wasted
            if wasted > max_wasted_energy:
                max_wasted_energy = wasted

        # Missed combo / charge timing: ending PLAYER_MAIN while Full Power ability is legal
        if (
            aid == "end_main_phase"
            and state.phase == TurnPhase.PLAYER_MAIN
            and state.pending_resolution is None
        ):
            if (
                player.power >= player.max_power
                and player.health < player.max_health
                and not player.is_exhausted
                and "activate_hero_ability" in legal_ids
            ):
                silas_skipped += 1
            if (
                hw.power >= hw.max_power
                and len(player.equipped_weapons) > 0
                and "activate_homeworld_ability" in legal_ids
            ):
                ylong_skipped += 1

        if aid == "activate_hero_ability":
            silas_activations += 1
        elif aid == "activate_homeworld_ability":
            ylong_activations += 1

        # Unfired equipped weapons at end of Attack Phase
        if aid == "end_attack_phase" and state.phase == TurnPhase.PLAYER_ATTACK:
            attack_phases_ended += 1
            legal_attacks = sum(1 for lid in legal_ids if lid.startswith("attack_weapon:"))
            if legal_attacks > 0:
                end_attack_with_unfired += 1
                unfired_weapons_total += legal_attacks

        # Draw-phase discard ordering under the no-shuffle rule
        if (
            state.phase == TurnPhase.PLAYER_DRAW
            and state.pending_resolution is None
            and aid.startswith(("discard_played:", "discard_hand:"))
        ):
            draw_discard_decisions += 1
            is_hand_discard = aid.startswith("discard_hand:")
            action_prefix = "discard_hand:" if is_hand_discard else "discard_played:"
            discard_prompt_actions = [
                a
                for a in step.pruned.kept
                if a.action.action_id.startswith(("discard_played:", "discard_hand:"))
            ]
            if len(discard_prompt_actions) > 1:
                draw_discard_nontrivial += 1
                card_map = _player_card_by_instance_id(state)
                chosen_inst_id = aid.split(":", 1)[1]
                chosen_card = card_map.get(chosen_inst_id)
                if chosen_card is not None:
                    draw_discard_by_type[chosen_card.card_type.value] += 1
                    later_hand_ids = later_discarded_hand_by_idx[step_pos]
                    alt_cards: list[CardInstance] = []
                    for alt_id in legal_ids:
                        if alt_id == aid or not alt_id.startswith(action_prefix):
                            continue
                        alt_inst = alt_id.split(":", 1)[1]
                        if is_hand_discard and alt_inst not in later_hand_ids:
                            continue
                        alt_card = card_map.get(alt_inst)
                        if alt_card is not None:
                            alt_cards.append(alt_card)
                    if any(ac.cost > chosen_card.cost for ac in alt_cards):
                        draw_discard_lower_before_higher += 1
                    if chosen_card.card_id in STARTER_FILLER_CARD_IDS and any(
                        ac.card_id not in STARTER_FILLER_CARD_IDS for ac in alt_cards
                    ):
                        draw_discard_starter_before_upgraded += 1

    early_economy = early_fuel + early_tech + early_slot
    early_ratio = (early_economy / early_weapon) if early_weapon > 0 else None
    avg_wasted = (
        total_wasted_energy / main_phases_ended if main_phases_ended > 0 else 0.0
    )

    initial_boss_hp = replay.initial_state.boss.health
    final_boss_hp = replay.final_state.boss.health
    boss_damage_dealt = max(0, initial_boss_hp - final_boss_hp)

    if replay.turn_progression:
        max_droids = max(p.droid_count for p in replay.turn_progression)
        max_minions = max(p.minion_count for p in replay.turn_progression)
        avg_droids = sum(p.droid_count for p in replay.turn_progression) / len(
            replay.turn_progression
        )
        turn_4_droids = next(
            (p.turn for p in replay.turn_progression if p.droid_count >= 4), None
        )
    else:
        max_droids = _droid_count(replay.final_state)
        max_minions = len(replay.final_state.boss.minions_in_play)
        avg_droids = float(max_droids)
        turn_4_droids = replay.turns if max_droids >= 4 else None

    final_droids = _droid_count(replay.final_state)

    suggested = _infer_suggested_tags(
        early_fuel=early_fuel,
        early_tech=early_tech,
        early_weapon=early_weapon,
        early_slot=early_slot,
        avg_wasted_energy=avg_wasted,
        silas_skipped=silas_skipped,
        ylong_skipped=ylong_skipped,
        end_attack_unfired_count=end_attack_with_unfired,
        starter_before_upgraded=draw_discard_starter_before_upgraded,
        boss_damage_dealt=boss_damage_dealt,
        final_droid_count=final_droids,
    )

    return GameDiagnostics(
        seed=replay.seed,
        agent_name=replay.agent_name,
        outcome=replay.outcome,
        won=replay.won,
        turns=replay.turns,
        agent_decisions=replay.agent_decisions,
        forced_actions=replay.forced_actions,
        early_turn_cutoff=early_turn_cutoff,
        early_fuel_acquisitions=early_fuel,
        early_tech_acquisitions=early_tech,
        early_weapon_acquisitions=early_weapon,
        early_slot_gains=early_slot,
        early_power_ups=early_power,
        early_economy_vs_weapon_ratio=early_ratio,
        total_fuel_acquisitions=total_fuel,
        total_tech_acquisitions=total_tech,
        total_weapon_acquisitions=total_weapon,
        total_slot_gains=total_slot,
        total_power_ups=total_power,
        total_overcharges=total_overcharges,
        purchases_by_deck=dict(sorted(purchases_by_deck.items())),
        main_phases_ended=main_phases_ended,
        total_wasted_energy=total_wasted_energy,
        avg_wasted_energy_per_main_phase=avg_wasted,
        max_wasted_energy=max_wasted_energy,
        silas_full_power_decisions_skipped=silas_skipped,
        silas_ability_activations=silas_activations,
        silas_exhausted_turn=replay.silas_exhausted_turn,
        ylong_full_power_decisions_skipped=ylong_skipped,
        ylong_ability_activations=ylong_activations,
        attack_phases_ended=attack_phases_ended,
        end_attack_with_unfired_weapons_count=end_attack_with_unfired,
        unfired_weapons_left_total=unfired_weapons_total,
        draw_discard_decisions=draw_discard_decisions,
        draw_discard_nontrivial_choices=draw_discard_nontrivial,
        draw_discard_lower_cost_before_higher_count=draw_discard_lower_before_higher,
        draw_discard_starter_before_upgraded_count=draw_discard_starter_before_upgraded,
        draw_discard_by_card_type=dict(sorted(draw_discard_by_type.items())),
        initial_boss_health=initial_boss_hp,
        final_boss_health=final_boss_hp,
        boss_damage_dealt=boss_damage_dealt,
        final_boss_level=replay.final_state.boss.level,
        max_droid_count=max_droids,
        final_droid_count=final_droids,
        avg_droid_count=avg_droids,
        max_minion_count=max_minions,
        turn_reached_4_droids=turn_4_droids,
        turn_progression=replay.turn_progression,
        suggested_tags=suggested,
    )


def aggregate_diagnostics(
    diagnostics: Sequence[GameDiagnostics],
) -> AggregateDiagnostics:
    """Aggregate per-game diagnostic signals across a slice of games."""
    if not diagnostics:
        return AggregateDiagnostics(
            num_games=0,
            num_wins=0,
            num_losses=0,
            win_rate=0.0,
            early_turn_cutoff=DEFAULT_EARLY_TURN_CUTOFF,
            avg_early_fuel_acquisitions=0.0,
            avg_early_tech_acquisitions=0.0,
            avg_early_weapon_acquisitions=0.0,
            avg_early_slot_gains=0.0,
            avg_early_power_ups=0.0,
            purchases_by_deck={},
            total_overcharges=0,
            total_main_phases_ended=0,
            total_wasted_energy=0,
            avg_wasted_energy_per_main_phase=0.0,
            total_silas_full_power_skipped=0,
            total_silas_activations=0,
            silas_exhausted_games=0,
            avg_silas_exhausted_turn=None,
            total_ylong_full_power_skipped=0,
            total_ylong_activations=0,
            total_end_attack_with_unfired_weapons=0,
            total_unfired_weapons_left=0,
            total_draw_discard_decisions=0,
            total_draw_discard_nontrivial_choices=0,
            total_draw_discard_lower_cost_before_higher=0,
            total_draw_discard_starter_before_upgraded=0,
            draw_discard_by_card_type={},
            avg_boss_damage_dealt=0.0,
            avg_final_boss_health=0.0,
            avg_max_droid_count=0.0,
            avg_final_droid_count=0.0,
            games_reached_4_droids=0,
            auto_signal_counts={},
        )

    n = len(diagnostics)
    num_wins = sum(1 for d in diagnostics if d.won)
    num_losses = n - num_wins

    purchases: Counter[str] = Counter()
    discard_types: Counter[str] = Counter()
    signal_counts: Counter[str] = Counter()
    exhaust_turns: list[int] = []

    for d in diagnostics:
        purchases.update(d.purchases_by_deck)
        discard_types.update(d.draw_discard_by_card_type)
        signal_counts.update(d.suggested_tags)
        if d.silas_exhausted_turn is not None:
            exhaust_turns.append(d.silas_exhausted_turn)

    total_main_phases = sum(d.main_phases_ended for d in diagnostics)
    total_wasted = sum(d.total_wasted_energy for d in diagnostics)

    return AggregateDiagnostics(
        num_games=n,
        num_wins=num_wins,
        num_losses=num_losses,
        win_rate=num_wins / n,
        early_turn_cutoff=diagnostics[0].early_turn_cutoff,
        avg_early_fuel_acquisitions=sum(d.early_fuel_acquisitions for d in diagnostics) / n,
        avg_early_tech_acquisitions=sum(d.early_tech_acquisitions for d in diagnostics) / n,
        avg_early_weapon_acquisitions=sum(d.early_weapon_acquisitions for d in diagnostics) / n,
        avg_early_slot_gains=sum(d.early_slot_gains for d in diagnostics) / n,
        avg_early_power_ups=sum(d.early_power_ups for d in diagnostics) / n,
        purchases_by_deck=dict(sorted(purchases.items())),
        total_overcharges=sum(d.total_overcharges for d in diagnostics),
        total_main_phases_ended=total_main_phases,
        total_wasted_energy=total_wasted,
        avg_wasted_energy_per_main_phase=(
            total_wasted / total_main_phases if total_main_phases > 0 else 0.0
        ),
        total_silas_full_power_skipped=sum(
            d.silas_full_power_decisions_skipped for d in diagnostics
        ),
        total_silas_activations=sum(d.silas_ability_activations for d in diagnostics),
        silas_exhausted_games=len(exhaust_turns),
        avg_silas_exhausted_turn=(
            sum(exhaust_turns) / len(exhaust_turns) if exhaust_turns else None
        ),
        total_ylong_full_power_skipped=sum(
            d.ylong_full_power_decisions_skipped for d in diagnostics
        ),
        total_ylong_activations=sum(d.ylong_ability_activations for d in diagnostics),
        total_end_attack_with_unfired_weapons=sum(
            d.end_attack_with_unfired_weapons_count for d in diagnostics
        ),
        total_unfired_weapons_left=sum(
            d.unfired_weapons_left_total for d in diagnostics
        ),
        total_draw_discard_decisions=sum(d.draw_discard_decisions for d in diagnostics),
        total_draw_discard_nontrivial_choices=sum(
            d.draw_discard_nontrivial_choices for d in diagnostics
        ),
        total_draw_discard_lower_cost_before_higher=sum(
            d.draw_discard_lower_cost_before_higher_count for d in diagnostics
        ),
        total_draw_discard_starter_before_upgraded=sum(
            d.draw_discard_starter_before_upgraded_count for d in diagnostics
        ),
        draw_discard_by_card_type=dict(sorted(discard_types.items())),
        avg_boss_damage_dealt=sum(d.boss_damage_dealt for d in diagnostics) / n,
        avg_final_boss_health=sum(d.final_boss_health for d in diagnostics) / n,
        avg_max_droid_count=sum(d.max_droid_count for d in diagnostics) / n,
        avg_final_droid_count=sum(d.final_droid_count for d in diagnostics) / n,
        games_reached_4_droids=sum(
            1 for d in diagnostics if d.turn_reached_4_droids is not None
        ),
        auto_signal_counts=dict(sorted(signal_counts.items())),
    )


# ---------------------------------------------------------------------------
# Reference-run comparison
# ---------------------------------------------------------------------------


def compare_against_reference(
    primary_games: Sequence[dict[str, Any]],
    ref_run: LoadedEvalRun,
    *,
    ref_agent: str | None = None,
) -> dict[str, Any]:
    """Compare primary games against a reference run on matching seeds."""
    available_agents = sorted({str(g["agent_name"]) for g in ref_run.games})
    if ref_agent is not None:
        if ref_agent not in available_agents:
            raise ValueError(
                f"Reference agent {ref_agent!r} not found in {ref_run.run_dir}. "
                f"Available: {', '.join(available_agents)}"
            )
        selected_ref_agent = ref_agent
    elif "heuristic" in available_agents:
        selected_ref_agent = "heuristic"
    elif available_agents:
        selected_ref_agent = available_agents[0]
    else:
        raise ValueError(f"No games found in reference run {ref_run.run_dir}")

    ref_by_seed = {
        int(g["seed"]): g
        for g in ref_run.games
        if str(g["agent_name"]) == selected_ref_agent
    }

    matched = 0
    ref_wins_primary_losses: list[dict[str, Any]] = []
    primary_wins_ref_losses: list[dict[str, Any]] = []
    both_won = 0
    both_lost = 0

    for g in primary_games:
        seed = int(g["seed"])
        ref = ref_by_seed.get(seed)
        if ref is None:
            continue
        matched += 1
        p_won = bool(g.get("won"))
        r_won = bool(ref.get("won"))
        if not p_won and r_won:
            ref_wins_primary_losses.append(
                {
                    "seed": seed,
                    "agent_name": str(g["agent_name"]),
                    "primary_outcome": str(g.get("outcome")),
                    "primary_turns": int(g.get("turns", 0)),
                    "ref_turns": int(ref.get("turns", 0)),
                    "ref_homeworld_health": int(ref.get("final_homeworld_health", 0)),
                }
            )
        elif p_won and not r_won:
            primary_wins_ref_losses.append(
                {
                    "seed": seed,
                    "agent_name": str(g["agent_name"]),
                    "primary_turns": int(g.get("turns", 0)),
                    "ref_outcome": str(ref.get("outcome")),
                    "ref_turns": int(ref.get("turns", 0)),
                }
            )
        elif p_won and r_won:
            both_won += 1
        else:
            both_lost += 1

    return {
        "reference_run_dir": str(ref_run.run_dir),
        "reference_agent": selected_ref_agent,
        "matched_games": matched,
        "both_won": both_won,
        "both_lost": both_lost,
        "losses_where_reference_won": ref_wins_primary_losses,
        "wins_where_reference_lost": primary_wins_ref_losses,
    }


# ---------------------------------------------------------------------------
# Failure-mode tagging schema & aggregation
# ---------------------------------------------------------------------------


def create_tag_template(
    diagnostics: Sequence[GameDiagnostics],
    *,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a starter ``diagnosis.json`` template for manual loss tagging."""
    ordered = sorted(diagnostics, key=lambda d: (d.agent_name, d.seed))
    entries = [
        {
            "agent_name": d.agent_name,
            "seed": d.seed,
            "outcome": d.outcome,
            "turns": d.turns,
            "tags": [],
            "turning_point_steps": [],
            "notes": "",
            "auto_signals": list(d.suggested_tags),
        }
        for d in ordered
    ]
    return {
        "schema_version": DIAGNOSIS_SCHEMA_VERSION,
        "run_dir": str(run_dir) if run_dir is not None else None,
        "canonical_tags": list(CANONICAL_FAILURE_TAGS),
        "entries": entries,
    }


def validate_tag_data(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a loaded failure-tag document against the canonical schema."""
    if not isinstance(data, dict):
        raise ValueError("Tag file root must be a JSON object.")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Tag file must contain an 'entries' list.")

    seen_keys: set[tuple[str, int]] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Tag entry {idx} must be a JSON object.")
        if "agent_name" not in entry or "seed" not in entry:
            raise ValueError(f"Tag entry {idx} must include 'agent_name' and 'seed'.")
        raw_agent_name = entry["agent_name"]
        if not isinstance(raw_agent_name, str) or not raw_agent_name:
            raise ValueError(
                f"Tag entry {idx} field 'agent_name' must be a non-empty string."
            )
        raw_seed = entry["seed"]
        if not isinstance(raw_seed, int) or isinstance(raw_seed, bool):
            raise ValueError(f"Tag entry {idx} field 'seed' must be an integer.")
        agent_name = raw_agent_name
        seed = raw_seed
        key = (agent_name, seed)
        if key in seen_keys:
            raise ValueError(f"Duplicate tag entry for agent={agent_name!r}, seed={seed}.")
        seen_keys.add(key)

        tags = entry.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError(f"Tag entry {idx} field 'tags' must be a list.")
        for tag in tags:
            if not isinstance(tag, str) or tag not in _CANONICAL_TAG_SET:
                raise ValueError(
                    f"Unknown failure tag {tag!r} in entry {idx}. "
                    f"Allowed: {', '.join(CANONICAL_FAILURE_TAGS)}"
                )

        steps = entry.get("turning_point_steps", [])
        if not isinstance(steps, list):
            raise ValueError(
                f"Tag entry {idx} field 'turning_point_steps' must be a list."
            )
        for step in steps:
            if not isinstance(step, int) or isinstance(step, bool) or step < 0:
                raise ValueError(
                    f"Invalid turning_point_steps entry {step!r} in entry {idx}; "
                    "expected non-negative integer step_index."
                )

        notes = entry.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"Tag entry {idx} field 'notes' must be a string.")

    return data


def load_tag_file(path: str | Path) -> dict[str, Any]:
    """Load and validate a ``diagnosis.json`` tag file."""
    file_path = Path(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return validate_tag_data(raw)


def write_tag_file(data: dict[str, Any], path: str | Path) -> Path:
    """Validate and write a ``diagnosis.json`` tag file."""
    validate_tag_data(data)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return file_path


def summarize_tags(
    tag_data: dict[str, Any],
    *,
    allowed_keys: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Aggregate canonical failure-mode tag counts and rates across reviewed games."""
    validate_tag_data(tag_data)
    entries = [
        e
        for e in tag_data["entries"]
        if allowed_keys is None
        or (str(e["agent_name"]), int(e["seed"])) in allowed_keys
    ]

    total = len(entries)
    tag_counts: Counter[str] = Counter()
    tagged_entries = 0
    reviewed_entries = 0
    turning_point_count = 0

    for entry in entries:
        unique_tags = set(entry.get("tags", []))
        steps = entry.get("turning_point_steps", [])
        notes = entry.get("notes", "").strip()
        if unique_tags:
            tagged_entries += 1
            for tag in unique_tags:
                tag_counts[tag] += 1
        if unique_tags or steps or notes:
            reviewed_entries += 1
        turning_point_count += len(steps)

    ordered_counts = {tag: int(tag_counts.get(tag, 0)) for tag in CANONICAL_FAILURE_TAGS}
    rates_of_tagged = {
        tag: (count / tagged_entries if tagged_entries > 0 else 0.0)
        for tag, count in ordered_counts.items()
    }
    rates_of_total = {
        tag: (count / total if total > 0 else 0.0)
        for tag, count in ordered_counts.items()
    }

    return {
        "total_entries": total,
        "reviewed_entries": reviewed_entries,
        "tagged_entries": tagged_entries,
        "untagged_entries": total - tagged_entries,
        "turning_point_count": turning_point_count,
        "tag_counts": ordered_counts,
        "tag_rates_of_tagged": rates_of_tagged,
        "tag_rates_of_total": rates_of_total,
    }


# ---------------------------------------------------------------------------
# Human-readable reporting
# ---------------------------------------------------------------------------


def format_diagnostics_report(
    game_diags: Sequence[GameDiagnostics],
    agg: AggregateDiagnostics,
    *,
    comparison: dict[str, Any] | None = None,
    tag_summary: dict[str, Any] | None = None,
) -> str:
    """Format a concise human-readable diagnostic report for terminal review."""
    lines: list[str] = []
    lines.append(
        f"Analyzed {agg.num_games} game(s): "
        f"{agg.num_wins} win(s), {agg.num_losses} loss(es) "
        f"(win rate {agg.win_rate * 100.0:.1f}%)"
    )

    if agg.num_games > 0:
        lines.append("")
        lines.append("Aggregate Diagnostic Signals:")
        lines.append(
            f"  Over-buying / economy (turns <= {agg.early_turn_cutoff}): "
            f"avg fuel={agg.avg_early_fuel_acquisitions:.2f}, "
            f"tech={agg.avg_early_tech_acquisitions:.2f}, "
            f"slots={agg.avg_early_slot_gains:.2f}, "
            f"weapons={agg.avg_early_weapon_acquisitions:.2f}, "
            f"power_ups={agg.avg_early_power_ups:.2f}"
        )
        if agg.purchases_by_deck:
            deck_str = ", ".join(f"{k}={v}" for k, v in agg.purchases_by_deck.items())
            lines.append(f"  Purchases by deck: {deck_str} (overcharges={agg.total_overcharges})")
        lines.append(
            f"  Wasted energy: total={agg.total_wasted_energy} across "
            f"{agg.total_main_phases_ended} main phase(s) "
            f"(avg={agg.avg_wasted_energy_per_main_phase:.2f}/main phase)"
        )
        silas_turn = (
            f"{agg.avg_silas_exhausted_turn:.1f}"
            if agg.avg_silas_exhausted_turn is not None
            else "n/a"
        )
        lines.append(
            f"  Combo / charge timing: "
            f"Silas full-power skips={agg.total_silas_full_power_skipped} "
            f"(activations={agg.total_silas_activations}, "
            f"exhausted={agg.silas_exhausted_games}/{agg.num_games}, "
            f"avg turn={silas_turn}); "
            f"Ylong full-power skips={agg.total_ylong_full_power_skipped} "
            f"(activations={agg.total_ylong_activations}); "
            f"end-attack w/ unfired weapons={agg.total_end_attack_with_unfired_weapons} "
            f"(weapons left={agg.total_unfired_weapons_left})"
        )
        lines.append(
            f"  Discard-order & targeting: "
            f"draw discards={agg.total_draw_discard_decisions} "
            f"(nontrivial={agg.total_draw_discard_nontrivial_choices}, "
            f"lower-before-higher={agg.total_draw_discard_lower_cost_before_higher}, "
            f"starter-before-upgraded={agg.total_draw_discard_starter_before_upgraded}); "
            f"avg boss dmg={agg.avg_boss_damage_dealt:.1f}, "
            f"avg final boss HP={agg.avg_final_boss_health:.1f}, "
            f"avg max/final droids={agg.avg_max_droid_count:.1f}/{agg.avg_final_droid_count:.1f} "
            f"(>=4 droids in {agg.games_reached_4_droids}/{agg.num_games})"
        )
        if agg.auto_signal_counts:
            sig_str = ", ".join(f"{k}={v}" for k, v in agg.auto_signal_counts.items())
            lines.append(f"  Suggested review signals: {sig_str}")

        lines.append("")
        lines.append("Per-Game Summary:")
        for d in game_diags:
            signals = ",".join(d.suggested_tags) if d.suggested_tags else "none"
            exh = f"T{d.silas_exhausted_turn}" if d.silas_exhausted_turn is not None else "no"
            lines.append(
                f"  - seed={d.seed} [{d.agent_name}] {d.outcome} T{d.turns} | "
                f"early F/T/S/W={d.early_fuel_acquisitions}/{d.early_tech_acquisitions}/"
                f"{d.early_slot_gains}/{d.early_weapon_acquisitions} | "
                f"waste={d.total_wasted_energy} ({d.avg_wasted_energy_per_main_phase:.1f}/m) | "
                f"skip S/Y={d.silas_full_power_decisions_skipped}/"
                f"{d.ylong_full_power_decisions_skipped} exh={exh} "
                f"unfired={d.unfired_weapons_left_total} | "
                f"disc(st<up)={d.draw_discard_starter_before_upgraded_count}/"
                f"{d.draw_discard_nontrivial_choices} | "
                f"boss_dmg={d.boss_damage_dealt} droids={d.max_droid_count}/{d.final_droid_count} | "
                f"signals=[{signals}]"
            )

    if comparison is not None:
        lines.append("")
        ref_losses = comparison["losses_where_reference_won"]
        lines.append(
            f"Reference Comparison ({comparison['reference_agent']} in "
            f"{comparison['reference_run_dir']}): "
            f"matched={comparison['matched_games']}, "
            f"both_won={comparison['both_won']}, both_lost={comparison['both_lost']}, "
            f"losses_where_ref_won={len(ref_losses)}"
        )
        if ref_losses:
            multiple_agents = len({item["agent_name"] for item in ref_losses}) > 1
            if multiple_agents:
                seeds_str = ", ".join(
                    f"{item['seed']} ({item['agent_name']})" for item in ref_losses
                )
            else:
                seeds_str = ", ".join(str(item["seed"]) for item in ref_losses)
            lines.append(f"  Priority review seeds (lost while ref won): {seeds_str}")

    if tag_summary is not None:
        lines.append("")
        lines.append(
            f"Failure Tags Summary: "
            f"{tag_summary['tagged_entries']}/{tag_summary['total_entries']} tagged "
            f"({tag_summary['untagged_entries']} untagged, "
            f"{tag_summary['turning_point_count']} turning-point ref(s))"
        )
        for tag in CANONICAL_FAILURE_TAGS:
            count = tag_summary["tag_counts"][tag]
            rate = tag_summary["tag_rates_of_tagged"][tag] * 100.0
            lines.append(f"  - {tag}: {count} ({rate:.1f}% of tagged)")

    return "\n".join(lines)
