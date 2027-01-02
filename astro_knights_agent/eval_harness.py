"""Fixed-seed evaluation harness, metrics aggregator, and trace writer.

Benchmarks ``RandomAgent``, ``HeuristicAgent``, and ``LLMAgent`` through the
same deterministic ``EngineAdapter`` loop over versioned market/RNG seed lists.
Tracks:
- Win rate and defeat breakdown by ``GameOutcome``.
- Average turns to win, average turns to loss, and overall average turns.
- Remaining homeworld HP on wins (mean, min, max).
- Pre-masking illegal-action rate, JSON/schema error rates, retry rate, and
  fallback rate for ``LLMAgent`` evaluations.
- Decision latency per turn and per decision (mean, p50, p95, min, max).
- State invariant violations (``check_state_invariants``), stalls, and
  exceptions.

Persists structured JSON summary and JSONL per-game / per-turn trajectory logs
for Phase 3 failure-mode diagnosis.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from astro_knights_engine import (
    Action,
    Agent,
    BossCardType,
    GameOutcome,
    GameState,
    HeuristicAgent,
    RandomAgent,
    check_state_invariants,
)

from .engine_adapter import EngineAdapter
from .few_shot import (
    FewShotDataset,
    FewShotExample,
    SUPPORTED_FEW_SHOT_MODES,
    load_few_shot_dataset,
)
from .llm_agent import (
    DEFAULT_SYSTEM_PROMPT,
    DecisionTrace,
    LLMAgent,
    TelemetrySummary,
    summarize_traces,
)
from .llm_client import (
    LLMClient,
    OpenAICompatibleLLMClient,
    TokenUsage,
    aggregate_token_usages,
    parse_extra_body_json,
    parse_temperature_env,
    token_usage_to_dict,
)
from .seeds import SEED_SUITE_VERSION

AgentFactory = Callable[[int], Agent]


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute percentile ``q`` in ``[0, 100]`` using linear interpolation."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (q / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + frac * (sorted_values[high] - sorted_values[low])



def _droid_count(state: GameState) -> int:
    return sum(
        1 for m in state.boss.minions_in_play if m.card_type == BossCardType.MINION_DROID
    )


def summarize_state_metadata(state: GameState) -> dict[str, Any]:
    """Build a compact JSON-serializable state snapshot for JSONL trace logs."""
    player = state.players[0]
    boss = state.boss
    hw = state.homeworld
    card_names = {c.id: c.name for c in state.card_catalog}
    market_summary: list[dict[str, Any]] = []
    for deck in state.market_row.supply_decks:
        top = deck.top_card
        market_summary.append(
            {
                "deck_id": deck.deck_id.value,
                "top_card_id": top.card_id if top is not None else None,
                "top_card_name": card_names.get(top.card_id, top.card_id)
                if top is not None
                else None,
                "remaining": len(deck.cards),
            }
        )
    return {
        "boss_name": boss.name,
        "boss_health": boss.health,
        "boss_max_health": boss.max_health,
        "boss_level": boss.level,
        "boss_phase": boss.active_phase.value,
        "minion_count": len(boss.minions_in_play),
        "droid_count": _droid_count(state),
        "boss_deck_size": len(boss.deck),
        "boss_discard_size": len(boss.discard_pile),
        "homeworld_health": hw.health,
        "homeworld_max_health": hw.max_health,
        "homeworld_power": hw.power,
        "player_health": player.health,
        "player_max_health": player.max_health,
        "player_energy": player.energy,
        "player_power": player.power,
        "player_slots_used": len(player.equipped_weapons),
        "player_slots": player.slots,
        "player_exhausted": player.is_exhausted,
        "hand_size": len(player.hand),
        "deck_size": len(player.deck),
        "discard_size": len(player.discard_pile),
        "play_area_size": len(player.play_area),
        "market": market_summary,
    }


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary distribution statistics for latency values in milliseconds."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }


def compute_latency_stats(values_ms: Sequence[float]) -> LatencyStats:
    """Compute mean, p50, p95, min, and max for a sequence of millisecond timings."""
    if not values_ms:
        return LatencyStats(
            count=0,
            mean_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )
    ordered = sorted(float(v) for v in values_ms)
    count = len(ordered)
    return LatencyStats(
        count=count,
        mean_ms=sum(ordered) / count,
        p50_ms=_percentile(ordered, 50.0),
        p95_ms=_percentile(ordered, 95.0),
        min_ms=ordered[0],
        max_ms=ordered[-1],
    )


@dataclass(frozen=True, slots=True)
class HomeworldHPStats:
    """Remaining homeworld HP statistics across winning games."""

    count: int
    mean: float | None
    min: int | None
    max: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "min": self.min,
            "max": self.max,
        }


@dataclass(frozen=True, slots=True)
class TurnTraceRecord:
    """Structured per-decision trajectory record persisted to ``turns.jsonl``."""

    seed: int
    agent_name: str
    step_index: int
    turn: int
    phase: str
    pending_kind: str | None
    legal_action_count: int
    prompt_action_count: int | None
    state_summary: dict[str, Any]
    raw_output: str | None
    reasoning: str | None
    chosen_action_id: str
    chosen_action_label: str | None
    chosen_action_number: int | None
    json_parse_ok: bool | None
    schema_valid: bool | None
    pre_masking_legal: bool | None
    initial_error: str | None
    initial_client_error: bool
    retry_count: int
    used_fallback: bool
    latency_ms: float
    initial_latency_ms: float | None
    token_usage: TokenUsage | None
    outcome: str
    reasoning_content: str | None = None
    finish_reason: str | None = None
    initial_truncated: bool = False
    fence_recovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "agent_name": self.agent_name,
            "step_index": self.step_index,
            "turn": self.turn,
            "phase": self.phase,
            "pending_kind": self.pending_kind,
            "legal_action_count": self.legal_action_count,
            "prompt_action_count": self.prompt_action_count,
            "state_summary": self.state_summary,
            "raw_output": self.raw_output,
            "reasoning": self.reasoning,
            "reasoning_content": self.reasoning_content,
            "chosen_action_id": self.chosen_action_id,
            "chosen_action_label": self.chosen_action_label,
            "chosen_action_number": self.chosen_action_number,
            "json_parse_ok": self.json_parse_ok,
            "schema_valid": self.schema_valid,
            "pre_masking_legal": self.pre_masking_legal,
            "initial_error": self.initial_error,
            "initial_client_error": self.initial_client_error,
            "initial_truncated": self.initial_truncated,
            "fence_recovered": self.fence_recovered,
            "finish_reason": self.finish_reason,
            "retry_count": self.retry_count,
            "used_fallback": self.used_fallback,
            "latency_ms": self.latency_ms,
            "initial_latency_ms": self.initial_latency_ms,
            "token_usage": token_usage_to_dict(self.token_usage),
            "outcome": self.outcome,
        }


@dataclass(frozen=True, slots=True)
class GameEvalRecord:
    """Structured per-game result record persisted to ``games.jsonl``."""

    seed: int
    agent_name: str
    agent_type: str
    is_llm_agent: bool
    outcome: str
    won: bool
    turns: int
    agent_decisions: int
    forced_actions: int
    total_steps: int
    stalled: bool
    invariant_violations: int
    error: str | None
    final_phase: str
    final_boss_health: int
    final_boss_level: int
    final_homeworld_health: int
    final_player_health: int
    final_droid_count: int
    decision_latency_ms_total: float
    avg_decision_latency_ms: float
    avg_latency_per_turn_ms: float
    pre_masking_legal_count: int
    pre_masking_illegal_count: int
    json_parse_error_count: int
    schema_invalid_count: int
    illegal_action_id_count: int
    client_error_count: int
    retried_decisions: int
    total_retries: int
    retry_recovered_count: int
    fallback_count: int
    token_usage: TokenUsage | None = None
    truncated_count: int = 0
    fence_recovered_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "agent_name": self.agent_name,
            "agent_type": self.agent_type,
            "is_llm_agent": self.is_llm_agent,
            "outcome": self.outcome,
            "won": self.won,
            "turns": self.turns,
            "agent_decisions": self.agent_decisions,
            "forced_actions": self.forced_actions,
            "total_steps": self.total_steps,
            "stalled": self.stalled,
            "invariant_violations": self.invariant_violations,
            "error": self.error,
            "final_phase": self.final_phase,
            "final_boss_health": self.final_boss_health,
            "final_boss_level": self.final_boss_level,
            "final_homeworld_health": self.final_homeworld_health,
            "final_player_health": self.final_player_health,
            "final_droid_count": self.final_droid_count,
            "decision_latency_ms_total": self.decision_latency_ms_total,
            "avg_decision_latency_ms": self.avg_decision_latency_ms,
            "avg_latency_per_turn_ms": self.avg_latency_per_turn_ms,
            "pre_masking_legal_count": self.pre_masking_legal_count,
            "pre_masking_illegal_count": self.pre_masking_illegal_count,
            "json_parse_error_count": self.json_parse_error_count,
            "schema_invalid_count": self.schema_invalid_count,
            "illegal_action_id_count": self.illegal_action_id_count,
            "truncated_count": self.truncated_count,
            "fence_recovered_count": self.fence_recovered_count,
            "client_error_count": self.client_error_count,
            "retried_decisions": self.retried_decisions,
            "total_retries": self.total_retries,
            "retry_recovered_count": self.retry_recovered_count,
            "fallback_count": self.fallback_count,
            "token_usage": token_usage_to_dict(self.token_usage),
        }


@dataclass(frozen=True, slots=True)
class EvalSummary:
    """Aggregated Phase 2 benchmark metrics across a fixed seed suite."""

    agent_name: str
    seed_set: str
    seed_suite_version: str
    seeds: tuple[int, ...]
    num_games: int
    wins: int
    losses: int
    win_rate: float
    defeats_by_outcome: dict[str, int]
    avg_turns: float
    avg_turns_to_win: float | None
    avg_turns_to_loss: float | None
    min_turns: int
    max_turns: int
    avg_steps: float
    avg_agent_decisions: float
    avg_forced_actions: float
    homeworld_hp_on_wins: HomeworldHPStats
    is_llm_agent: bool
    total_agent_decisions: int
    pre_masking_illegal_rate: float | None
    json_parse_error_rate: float | None
    schema_error_rate: float | None
    illegal_action_id_rate: float | None
    client_error_count: int
    retry_rate: float | None
    fallback_rate: float | None
    total_decision_latency_ms: float
    avg_latency_per_turn_ms: float
    latency_per_turn_ms: LatencyStats
    decision_latency_ms: LatencyStats
    llm_telemetry: TelemetrySummary | None
    invariant_violations: int
    stalled_games: int
    exceptions: int
    failure_details: tuple[dict[str, Any], ...]
    model: str | None = None
    metadata: dict[str, Any] | None = None
    truncated_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "seed_set": self.seed_set,
            "seed_suite_version": self.seed_suite_version,
            "seeds": list(self.seeds),
            "num_games": self.num_games,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "defeats_by_outcome": self.defeats_by_outcome,
            "avg_turns": self.avg_turns,
            "avg_turns_to_win": self.avg_turns_to_win,
            "avg_turns_to_loss": self.avg_turns_to_loss,
            "min_turns": self.min_turns,
            "max_turns": self.max_turns,
            "avg_steps": self.avg_steps,
            "avg_agent_decisions": self.avg_agent_decisions,
            "avg_forced_actions": self.avg_forced_actions,
            "homeworld_hp_on_wins": self.homeworld_hp_on_wins.to_dict(),
            "is_llm_agent": self.is_llm_agent,
            "total_agent_decisions": self.total_agent_decisions,
            "pre_masking_illegal_rate": self.pre_masking_illegal_rate,
            "json_parse_error_rate": self.json_parse_error_rate,
            "schema_error_rate": self.schema_error_rate,
            "illegal_action_id_rate": self.illegal_action_id_rate,
            "truncated_rate": self.truncated_rate,
            "client_error_count": self.client_error_count,
            "retry_rate": self.retry_rate,
            "fallback_rate": self.fallback_rate,
            "total_decision_latency_ms": self.total_decision_latency_ms,
            "avg_latency_per_turn_ms": self.avg_latency_per_turn_ms,
            "latency_per_turn_ms": self.latency_per_turn_ms.to_dict(),
            "decision_latency_ms": self.decision_latency_ms.to_dict(),
            "llm_telemetry": self.llm_telemetry.to_dict()
            if self.llm_telemetry is not None
            else None,
            "invariant_violations": self.invariant_violations,
            "stalled_games": self.stalled_games,
            "exceptions": self.exceptions,
            "failure_details": list(self.failure_details),
            "model": self.model,
            "metadata": dict(self.metadata) if self.metadata is not None else {},
        }


@dataclass(frozen=True, slots=True)
class EvalRunResult:
    """Complete output of evaluating one agent across a seed suite."""

    summary: EvalSummary
    games: tuple[GameEvalRecord, ...]
    turns: tuple[TurnTraceRecord, ...]



def summarize_eval_results(
    games: Sequence[GameEvalRecord],
    *,
    turns: Sequence[TurnTraceRecord] = (),
    llm_traces: Sequence[DecisionTrace] = (),
    agent_name: str | None = None,
    seed_set: str = "custom",
    seed_suite_version: str = SEED_SUITE_VERSION,
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalSummary:
    """Aggregate per-game records (and optional turn/LLM traces) into an ``EvalSummary``."""
    if not games:
        raise ValueError("games must be non-empty.")

    resolved_name = agent_name if agent_name is not None else games[0].agent_name
    seeds = tuple(g.seed for g in games)
    num_games = len(games)

    wins = 0
    losses = 0
    win_turns: list[int] = []
    loss_turns: list[int] = []
    win_hw_hps: list[int] = []
    outcome_counts: Counter[str] = Counter()
    failure_details: list[dict[str, Any]] = []
    invariant_violations = 0
    stalled_games = 0
    exceptions = 0

    for g in games:
        invariant_violations += g.invariant_violations
        if g.stalled:
            stalled_games += 1
            failure_details.append(g.to_dict())
        elif g.invariant_violations > 0:
            failure_details.append(g.to_dict())
        elif g.error is not None:
            exceptions += 1
            failure_details.append(g.to_dict())
        elif g.outcome == GameOutcome.VICTORY.value:
            wins += 1
            win_turns.append(g.turns)
            win_hw_hps.append(g.final_homeworld_health)
        elif g.outcome != GameOutcome.IN_PROGRESS.value:
            losses += 1
            loss_turns.append(g.turns)
            outcome_counts[g.outcome] += 1

    all_turns = [g.turns for g in games]
    total_turns = sum(all_turns)
    total_steps = sum(g.total_steps for g in games)
    total_agent_decisions = sum(g.agent_decisions for g in games)
    total_forced_actions = sum(g.forced_actions for g in games)

    hw_stats = HomeworldHPStats(
        count=len(win_hw_hps),
        mean=(sum(win_hw_hps) / len(win_hw_hps)) if win_hw_hps else None,
        min=min(win_hw_hps) if win_hw_hps else None,
        max=max(win_hw_hps) if win_hw_hps else None,
    )

    is_llm_agent = any(g.is_llm_agent for g in games) or bool(llm_traces)
    llm_telemetry: TelemetrySummary | None = None
    pre_masking_illegal_rate: float | None = None
    json_parse_error_rate: float | None = None
    schema_error_rate: float | None = None
    illegal_action_id_rate: float | None = None
    truncated_rate: float | None = None
    client_error_count = 0
    retry_rate: float | None = None
    fallback_rate: float | None = None

    if is_llm_agent:
        if llm_traces:
            llm_telemetry = summarize_traces(llm_traces)
            model_decisions = llm_telemetry.total_decisions - llm_telemetry.client_error_count
            pre_masking_illegal_rate = llm_telemetry.pre_masking_illegal_rate
            json_parse_error_rate = (
                llm_telemetry.json_parse_error_count / model_decisions
                if model_decisions > 0
                else 0.0
            )
            schema_error_rate = (
                llm_telemetry.schema_invalid_count / model_decisions
                if model_decisions > 0
                else 0.0
            )
            illegal_action_id_rate = (
                llm_telemetry.illegal_action_id_count / model_decisions
                if model_decisions > 0
                else 0.0
            )
            truncated_rate = (
                llm_telemetry.truncated_count / model_decisions
                if model_decisions > 0
                else 0.0
            )
            client_error_count = llm_telemetry.client_error_count
            retried_decisions = sum(1 for t in llm_traces if t.retry_count > 0)
            retry_rate = (
                retried_decisions / llm_telemetry.total_decisions
                if llm_telemetry.total_decisions > 0
                else 0.0
            )
            fallback_rate = (
                llm_telemetry.fallback_count / llm_telemetry.total_decisions
                if llm_telemetry.total_decisions > 0
                else 0.0
            )
        else:
            legal_sum = sum(g.pre_masking_legal_count for g in games)
            illegal_sum = sum(g.pre_masking_illegal_count for g in games)
            json_err_sum = sum(g.json_parse_error_count for g in games)
            schema_err_sum = sum(g.schema_invalid_count for g in games)
            illegal_id_sum = sum(g.illegal_action_id_count for g in games)
            truncated_sum = sum(g.truncated_count for g in games)
            fence_recovered_sum = sum(g.fence_recovered_count for g in games)
            client_error_count = sum(g.client_error_count for g in games)
            retried_sum = sum(g.retried_decisions for g in games)
            total_retries = sum(g.total_retries for g in games)
            retry_recovered = sum(g.retry_recovered_count for g in games)
            fallback_sum = sum(g.fallback_count for g in games)
            total_decisions = legal_sum + illegal_sum + client_error_count
            model_decisions = legal_sum + illegal_sum
            total_lat = sum(g.decision_latency_ms_total for g in games)
            agg_usage = aggregate_token_usages([g.token_usage for g in games])

            pre_masking_illegal_rate = (
                illegal_sum / model_decisions if model_decisions > 0 else 0.0
            )
            json_parse_error_rate = (
                json_err_sum / model_decisions if model_decisions > 0 else 0.0
            )
            schema_error_rate = (
                schema_err_sum / model_decisions if model_decisions > 0 else 0.0
            )
            illegal_action_id_rate = (
                illegal_id_sum / model_decisions if model_decisions > 0 else 0.0
            )
            truncated_rate = (
                truncated_sum / model_decisions if model_decisions > 0 else 0.0
            )
            retry_rate = retried_sum / total_decisions if total_decisions > 0 else 0.0
            fallback_rate = fallback_sum / total_decisions if total_decisions > 0 else 0.0
            llm_telemetry = TelemetrySummary(
                total_decisions=total_decisions,
                pre_masking_legal_count=legal_sum,
                pre_masking_illegal_count=illegal_sum,
                pre_masking_illegal_rate=pre_masking_illegal_rate,
                json_parse_error_count=json_err_sum,
                schema_invalid_count=schema_err_sum,
                illegal_action_id_count=illegal_id_sum,
                client_error_count=client_error_count,
                retry_recovered_count=retry_recovered,
                fallback_count=fallback_sum,
                total_retries=total_retries,
                total_latency_ms=total_lat,
                avg_latency_ms=(total_lat / total_decisions) if total_decisions > 0 else 0.0,
                total_prompt_tokens=(
                    agg_usage.prompt_tokens
                    if agg_usage is not None and agg_usage.prompt_tokens is not None
                    else 0
                ),
                total_completion_tokens=(
                    agg_usage.completion_tokens
                    if agg_usage is not None and agg_usage.completion_tokens is not None
                    else 0
                ),
                total_tokens=(
                    agg_usage.total_tokens
                    if agg_usage is not None and agg_usage.total_tokens is not None
                    else 0
                ),
                truncated_count=truncated_sum,
                total_reasoning_tokens=(
                    agg_usage.reasoning_tokens
                    if agg_usage is not None and agg_usage.reasoning_tokens is not None
                    else 0
                ),
                fence_recovered_count=fence_recovered_sum,
            )

    total_latency_ms = sum(g.decision_latency_ms_total for g in games)
    avg_latency_per_turn_ms = (
        total_latency_ms / total_turns if total_turns > 0 else 0.0
    )
    if turns:
        turn_totals: dict[tuple[str, int, int], float] = {}
        for t in turns:
            key = (t.agent_name, t.seed, t.turn)
            turn_totals[key] = turn_totals.get(key, 0.0) + t.latency_ms
        per_turn_latencies: Sequence[float] = list(turn_totals.values())
    else:
        per_turn_latencies = [g.avg_latency_per_turn_ms for g in games]
    latency_per_turn_stats = compute_latency_stats(per_turn_latencies)
    decision_latencies = [t.latency_ms for t in turns]
    if not decision_latencies and llm_traces:
        decision_latencies = [t.latency_ms for t in llm_traces]
    decision_latency_stats = compute_latency_stats(decision_latencies)

    return EvalSummary(
        agent_name=resolved_name,
        seed_set=seed_set,
        seed_suite_version=seed_suite_version,
        seeds=seeds,
        num_games=num_games,
        wins=wins,
        losses=losses,
        win_rate=wins / num_games,
        defeats_by_outcome=dict(sorted(outcome_counts.items())),
        avg_turns=total_turns / num_games,
        avg_turns_to_win=(sum(win_turns) / len(win_turns)) if win_turns else None,
        avg_turns_to_loss=(sum(loss_turns) / len(loss_turns)) if loss_turns else None,
        min_turns=min(all_turns),
        max_turns=max(all_turns),
        avg_steps=total_steps / num_games,
        avg_agent_decisions=total_agent_decisions / num_games,
        avg_forced_actions=total_forced_actions / num_games,
        homeworld_hp_on_wins=hw_stats,
        is_llm_agent=is_llm_agent,
        total_agent_decisions=total_agent_decisions,
        pre_masking_illegal_rate=pre_masking_illegal_rate,
        json_parse_error_rate=json_parse_error_rate,
        schema_error_rate=schema_error_rate,
        illegal_action_id_rate=illegal_action_id_rate,
        truncated_rate=truncated_rate,
        client_error_count=client_error_count,
        retry_rate=retry_rate,
        fallback_rate=fallback_rate,
        total_decision_latency_ms=total_latency_ms,
        avg_latency_per_turn_ms=avg_latency_per_turn_ms,
        latency_per_turn_ms=latency_per_turn_stats,
        decision_latency_ms=decision_latency_stats,
        llm_telemetry=llm_telemetry,
        invariant_violations=invariant_violations,
        stalled_games=stalled_games,
        exceptions=exceptions,
        failure_details=tuple(failure_details),
        model=model,
        metadata=dict(metadata) if metadata is not None else {},
    )


def _run_single_game(
    seed: int,
    agent: Agent,
    *,
    adapter: EngineAdapter,
    max_steps: int,
    verify_invariants: bool,
) -> tuple[GameEvalRecord, list[TurnTraceRecord], list[DecisionTrace]]:
    state = adapter.initial_state(rng_seed=seed)
    is_llm = isinstance(agent, LLMAgent)
    agent_decisions = 0
    forced_actions = 0
    consecutive_forced = 0
    stalled = False
    invariant_violations = 0
    error: str | None = None
    last_action_id: str | None = None

    pending_turns: list[dict[str, Any]] = []
    game_llm_traces: list[DecisionTrace] = []
    decision_latencies: list[float] = []

    try:
        if verify_invariants:
            try:
                check_state_invariants(state)
            except AssertionError as exc:
                invariant_violations += 1
                error = f"InvariantViolation: {exc} (seed={seed}, step=0)"

        while error is None and state.outcome == GameOutcome.IN_PROGRESS:
            total_steps = agent_decisions + forced_actions
            if total_steps >= max_steps:
                stalled = True
                error = f"Stalled: exceeded max_steps={max_steps} at phase={state.phase.value}"
                break

            legal: list[Action] = adapter.legal_actions(state)
            if not legal:
                stalled = True
                error = f"Stalled: no legal actions in phase={state.phase.value}"
                break

            if adapter.is_forced_step(state, legal):
                if consecutive_forced >= adapter.max_forced_steps:
                    raise RuntimeError(
                        f"Exceeded max_forced_steps={adapter.max_forced_steps} "
                        f"at phase={state.phase.value!r}"
                    )
                prev_state = state
                prev_hash = hash(prev_state) if verify_invariants else None
                action = legal[0]
                last_action_id = action.action_id
                state = adapter.step(state, action.action_id)
                forced_actions += 1
                consecutive_forced += 1
                if verify_invariants:
                    try:
                        if hash(prev_state) != prev_hash:
                            raise AssertionError(
                                "Illegal in-place mutation detected on previous GameState."
                            )
                        check_state_invariants(state)
                    except AssertionError as exc:
                        invariant_violations += 1
                        error = (
                            f"InvariantViolation: {exc} "
                            f"(seed={seed}, step={agent_decisions + forced_actions}, "
                            f"last_action={last_action_id!r})"
                        )
                        break
                continue

            consecutive_forced = 0
            state_meta = summarize_state_metadata(state)
            legal_by_id = {a.action_id: a for a in legal}
            step_turn = state.turn_number
            step_phase = state.phase.value
            step_pending = (
                state.pending_resolution.kind
                if state.pending_resolution is not None
                else None
            )

            prev_trace_count = len(agent.traces) if is_llm else 0
            started = time.perf_counter()
            action_id = agent.select_action(state, legal)
            wall_ms = (time.perf_counter() - started) * 1000.0
            last_action_id = action_id

            llm_trace: DecisionTrace | None = None
            if is_llm and len(agent.traces) > prev_trace_count:
                llm_trace = agent.traces[-1]
                game_llm_traces.append(llm_trace)
                latency_ms = llm_trace.latency_ms
            else:
                latency_ms = wall_ms
            decision_latencies.append(latency_ms)

            chosen_action = legal_by_id.get(action_id)
            pending_turns.append(
                {
                    "seed": seed,
                    "agent_name": agent.name,
                    "step_index": agent_decisions,
                    "turn": step_turn,
                    "phase": step_phase,
                    "pending_kind": step_pending,
                    "legal_action_count": len(legal),
                    "prompt_action_count": (
                        llm_trace.prompt_action_count if llm_trace is not None else None
                    ),
                    "state_summary": state_meta,
                    "raw_output": llm_trace.raw_output if llm_trace is not None else None,
                    "reasoning": llm_trace.reasoning if llm_trace is not None else None,
                    "chosen_action_id": action_id,
                    "chosen_action_label": (
                        chosen_action.label if chosen_action is not None else None
                    ),
                    "chosen_action_number": (
                        llm_trace.chosen_action_number if llm_trace is not None else None
                    ),
                    "json_parse_ok": (
                        llm_trace.json_parse_ok if llm_trace is not None else None
                    ),
                    "schema_valid": (
                        llm_trace.schema_valid if llm_trace is not None else None
                    ),
                    "pre_masking_legal": (
                        llm_trace.pre_masking_legal if llm_trace is not None else None
                    ),
                    "initial_error": (
                        llm_trace.initial_error if llm_trace is not None else None
                    ),
                    "initial_client_error": (
                        llm_trace.initial_client_error if llm_trace is not None else False
                    ),
                    "retry_count": llm_trace.retry_count if llm_trace is not None else 0,
                    "used_fallback": (
                        llm_trace.used_fallback if llm_trace is not None else False
                    ),
                    "latency_ms": latency_ms,
                    "initial_latency_ms": (
                        llm_trace.initial_latency_ms if llm_trace is not None else None
                    ),
                    "token_usage": llm_trace.token_usage if llm_trace is not None else None,
                    "reasoning_content": (
                        llm_trace.reasoning_content if llm_trace is not None else None
                    ),
                    "finish_reason": (
                        llm_trace.finish_reason if llm_trace is not None else None
                    ),
                    "initial_truncated": (
                        llm_trace.initial_truncated if llm_trace is not None else False
                    ),
                    "fence_recovered": (
                        llm_trace.fence_recovered if llm_trace is not None else False
                    ),
                }
            )

            agent_decisions += 1
            prev_state = state
            prev_hash = hash(prev_state) if verify_invariants else None
            state = adapter.step(state, action_id)

            if verify_invariants:
                try:
                    if hash(prev_state) != prev_hash:
                        raise AssertionError(
                            "Illegal in-place mutation detected on previous GameState."
                        )
                    check_state_invariants(state)
                except AssertionError as exc:
                    invariant_violations += 1
                    error = (
                        f"InvariantViolation: {exc} "
                        f"(seed={seed}, step={agent_decisions + forced_actions}, "
                        f"last_action={last_action_id!r})"
                    )
                    break
    except Exception as exc:
        ctx = (
            f" (seed={seed}, step={agent_decisions + forced_actions}, "
            f"last_action={last_action_id!r})"
        )
        error = f"{type(exc).__name__}: {exc}{ctx}"

    outcome_value = state.outcome.value
    turn_records = [TurnTraceRecord(**entry, outcome=outcome_value) for entry in pending_turns]

    total_latency_ms = sum(decision_latencies)
    turns = state.turn_number
    avg_decision_latency = (
        total_latency_ms / len(decision_latencies) if decision_latencies else 0.0
    )
    avg_latency_per_turn = total_latency_ms / max(turns, 1)

    llm_summary = summarize_traces(game_llm_traces) if game_llm_traces else None
    retried_decisions = sum(1 for t in game_llm_traces if t.retry_count > 0)
    token_usage = aggregate_token_usages([t.token_usage for t in game_llm_traces])

    won = (
        not stalled
        and error is None
        and invariant_violations == 0
        and state.outcome == GameOutcome.VICTORY
    )

    game_record = GameEvalRecord(
        seed=seed,
        agent_name=agent.name,
        agent_type=type(agent).__name__,
        is_llm_agent=is_llm,
        outcome=outcome_value,
        won=won,
        turns=turns,
        agent_decisions=agent_decisions,
        forced_actions=forced_actions,
        total_steps=agent_decisions + forced_actions,
        stalled=stalled,
        invariant_violations=invariant_violations,
        error=error,
        final_phase=state.phase.value,
        final_boss_health=state.boss.health,
        final_boss_level=state.boss.level,
        final_homeworld_health=state.homeworld.health,
        final_player_health=state.players[0].health,
        final_droid_count=_droid_count(state),
        decision_latency_ms_total=total_latency_ms,
        avg_decision_latency_ms=avg_decision_latency,
        avg_latency_per_turn_ms=avg_latency_per_turn,
        pre_masking_legal_count=(
            llm_summary.pre_masking_legal_count if llm_summary is not None else 0
        ),
        pre_masking_illegal_count=(
            llm_summary.pre_masking_illegal_count if llm_summary is not None else 0
        ),
        json_parse_error_count=(
            llm_summary.json_parse_error_count if llm_summary is not None else 0
        ),
        schema_invalid_count=(
            llm_summary.schema_invalid_count if llm_summary is not None else 0
        ),
        illegal_action_id_count=(
            llm_summary.illegal_action_id_count if llm_summary is not None else 0
        ),
        client_error_count=(
            llm_summary.client_error_count if llm_summary is not None else 0
        ),
        retried_decisions=retried_decisions,
        total_retries=llm_summary.total_retries if llm_summary is not None else 0,
        retry_recovered_count=(
            llm_summary.retry_recovered_count if llm_summary is not None else 0
        ),
        fallback_count=llm_summary.fallback_count if llm_summary is not None else 0,
        token_usage=token_usage,
        truncated_count=llm_summary.truncated_count if llm_summary is not None else 0,
        fence_recovered_count=(
            llm_summary.fence_recovered_count if llm_summary is not None else 0
        ),
    )
    return game_record, turn_records, game_llm_traces


def evaluate_agent(
    agent_factory: AgentFactory,
    seeds: Sequence[int],
    *,
    seed_set: str = "custom",
    seed_suite_version: str = SEED_SUITE_VERSION,
    max_steps: int = 1000,
    verify_invariants: bool = True,
    adapter: EngineAdapter | None = None,
    agent_name: str | None = None,
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalRunResult:
    """Run one agent across ``seeds`` and return summary, game, and turn records."""
    if not seeds:
        raise ValueError("seeds must be non-empty.")
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")

    runner = adapter if adapter is not None else EngineAdapter()
    games: list[GameEvalRecord] = []
    all_turns: list[TurnTraceRecord] = []
    all_llm_traces: list[DecisionTrace] = []

    for seed in seeds:
        agent = agent_factory(seed)
        game_record, game_turns, game_llm_traces = _run_single_game(
            seed,
            agent,
            adapter=runner,
            max_steps=max_steps,
            verify_invariants=verify_invariants,
        )
        games.append(game_record)
        all_turns.extend(game_turns)
        all_llm_traces.extend(game_llm_traces)

    summary = summarize_eval_results(
        games,
        turns=all_turns,
        llm_traces=all_llm_traces,
        agent_name=agent_name,
        seed_set=seed_set,
        seed_suite_version=seed_suite_version,
        model=model,
        metadata=metadata,
    )
    return EvalRunResult(
        summary=summary,
        games=tuple(games),
        turns=tuple(all_turns),
    )


def compare_agents(
    agent_specs: Sequence[tuple[str, AgentFactory, str | None]],
    seeds: Sequence[int],
    *,
    seed_set: str = "custom",
    seed_suite_version: str = SEED_SUITE_VERSION,
    max_steps: int = 1000,
    verify_invariants: bool = True,
    adapter: EngineAdapter | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[EvalRunResult]:
    """Evaluate multiple ``(name, factory, model)`` agents on the identical ``seeds``."""
    results: list[EvalRunResult] = []
    for name, factory, model in agent_specs:
        results.append(
            evaluate_agent(
                factory,
                seeds,
                seed_set=seed_set,
                seed_suite_version=seed_suite_version,
                max_steps=max_steps,
                verify_invariants=verify_invariants,
                adapter=adapter,
                agent_name=name,
                model=model,
                metadata=metadata,
            )
        )
    return results


def _build_openai_client(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    omit_temperature: bool = False,
    timeout_s: float | None = None,
    max_tokens: int | None = None,
    response_format: str | None = None,
    extra_body: dict[str, Any] | None = None,
    allow_empty_api_key: bool = False,
) -> OpenAICompatibleLLMClient:
    if omit_temperature and temperature is not None:
        raise ValueError("Cannot specify both temperature and omit_temperature.")

    resolved_api_key = (
        api_key
        if api_key is not None
        else (os.getenv("ASTRO_KNIGHTS_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "")
    )
    if not resolved_api_key and not allow_empty_api_key:
        raise ValueError(
            "Missing API key. Set ASTRO_KNIGHTS_LLM_API_KEY or OPENAI_API_KEY, "
            "or pass --allow-empty-api-key for local endpoints."
        )

    resolved_base_url = (
        base_url
        or os.getenv("ASTRO_KNIGHTS_LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    resolved_model = (
        model
        or os.getenv("ASTRO_KNIGHTS_LLM_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    if not resolved_model:
        raise ValueError(
            "Missing model name. Pass --model or set ASTRO_KNIGHTS_LLM_MODEL / OPENAI_MODEL."
        )

    if omit_temperature:
        resolved_temp: float | None = None
    elif temperature is not None:
        resolved_temp = temperature
    else:
        resolved_temp = parse_temperature_env(
            os.getenv("ASTRO_KNIGHTS_LLM_TEMPERATURE"),
            default=0.0,
        )

    raw_timeout = (os.getenv("ASTRO_KNIGHTS_LLM_TIMEOUT") or "").strip()
    resolved_timeout = (
        timeout_s if timeout_s is not None else (float(raw_timeout) if raw_timeout else 60.0)
    )

    raw_max_tokens = (os.getenv("ASTRO_KNIGHTS_LLM_MAX_TOKENS") or "").strip()
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else (int(raw_max_tokens) if raw_max_tokens else None)
    )

    raw_response_format = (os.getenv("ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT") or "").strip()
    resolved_response_format = (
        response_format
        if response_format is not None
        else (raw_response_format if raw_response_format else "json_schema")
    )

    resolved_extra_body = (
        extra_body
        if extra_body is not None
        else parse_extra_body_json(os.getenv("ASTRO_KNIGHTS_LLM_EXTRA_BODY"))
    )

    return OpenAICompatibleLLMClient(
        model=resolved_model,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        temperature=resolved_temp,
        timeout_s=resolved_timeout,
        max_tokens=resolved_max_tokens,
        response_format=resolved_response_format,
        extra_body=resolved_extra_body,
    )


def build_agent_factory(
    agent_spec: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    omit_temperature: bool = False,
    timeout_s: float | None = None,
    max_tokens: int | None = None,
    response_format: str | None = None,
    extra_body: dict[str, Any] | None = None,
    max_retries: int = 2,
    include_card_context: bool = True,
    max_discard_cards: int | None = None,
    strip_markdown_fences: bool = False,
    system_prompt: str | None = None,
    few_shot: FewShotDataset | Sequence[FewShotExample] | str | Path | None = None,
    few_shot_mode: str = "static",
    allow_empty_api_key: bool = False,
    client: LLMClient | None = None,
) -> tuple[str, AgentFactory, str | None]:
    """Build ``(agent_name, factory, model_label)`` for ``random``, ``heuristic``, or ``llm``."""
    key = agent_spec.strip().lower()
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")
    if max_discard_cards is not None and max_discard_cards < 1:
        raise ValueError(
            f"max_discard_cards must be >= 1 or None, got {max_discard_cards}"
        )
    normalized_few_shot_mode = (
        few_shot_mode.strip().lower() if isinstance(few_shot_mode, str) else ""
    )
    if normalized_few_shot_mode not in SUPPORTED_FEW_SHOT_MODES:
        raise ValueError(
            f"Unsupported few_shot_mode {few_shot_mode!r}. "
            f"Expected one of: {', '.join(SUPPORTED_FEW_SHOT_MODES)}."
        )
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError(
            f"system_prompt must be a string or None, got {type(system_prompt).__name__}."
        )
    resolved_system_prompt = (
        system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    )
    resolved_few_shot: FewShotDataset | Sequence[FewShotExample] | None
    if few_shot is None:
        resolved_few_shot = None
    elif isinstance(few_shot, (str, Path)):
        resolved_few_shot = load_few_shot_dataset(few_shot)
    elif isinstance(few_shot, FewShotDataset):
        resolved_few_shot = few_shot
    elif isinstance(few_shot, (bytes,)) or not isinstance(few_shot, Sequence):
        raise ValueError(
            "few_shot must be a FewShotDataset, sequence of FewShotExample, path, or None."
        )
    else:
        for idx, ex in enumerate(few_shot):
            if not isinstance(ex, FewShotExample):
                raise ValueError(
                    f"few_shot[{idx}] must be a FewShotExample, got {type(ex).__name__}."
                )
        resolved_few_shot = tuple(few_shot)
    if key == "random":
        return "random", (lambda seed: RandomAgent(seed=seed, name="random")), None
    if key == "heuristic":
        return "heuristic", (lambda seed: HeuristicAgent(name="heuristic")), None
    if key == "llm":
        resolved_client = (
            client
            if client is not None
            else _build_openai_client(
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
                omit_temperature=omit_temperature,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
                response_format=response_format,
                extra_body=extra_body,
                allow_empty_api_key=allow_empty_api_key,
            )
        )
        model_label = model or getattr(resolved_client, "model", None)
        display_name = f"llm:{model_label}" if model_label else "llm"

        def _make_llm(seed: int) -> Agent:
            del seed
            return LLMAgent(
                resolved_client,
                name=display_name,
                max_retries=max_retries,
                system_prompt=resolved_system_prompt,
                few_shot_examples=resolved_few_shot,
                few_shot_mode=normalized_few_shot_mode,
                include_card_context=include_card_context,
                max_discard_cards=max_discard_cards,
                strip_markdown_fences=strip_markdown_fences,
            )

        return display_name, _make_llm, model_label

    raise ValueError(
        f"Unknown agent {agent_spec!r}. Supported agents: random, heuristic, llm"
    )


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100.0:.1f}%" if value is not None else "n/a"


def _fmt_float(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def format_comparison_table(summaries: Sequence[EvalSummary]) -> str:
    """Format a human-readable side-by-side comparison table for ``summaries``."""
    if not summaries:
        return "No evaluation results."

    headers = [
        "Agent",
        "Games",
        "Win%",
        "Turns(All/W/L)",
        "HW HP(W mean[min-max])",
        "Illegal%",
        "JSON/Sch%",
        "Retry%",
        "Fallback%",
        "Lat/Turn(ms)",
        "Lat/Dec mean/p50/p95(ms)",
        "Inv/Stall/Err",
    ]
    rows: list[list[str]] = []
    for s in summaries:
        turns_str = (
            f"{s.avg_turns:.2f}/{_fmt_float(s.avg_turns_to_win)}/"
            f"{_fmt_float(s.avg_turns_to_loss)}"
        )
        hw = s.homeworld_hp_on_wins
        if hw.count > 0 and hw.mean is not None:
            hw_str = f"{hw.mean:.1f}[{hw.min}-{hw.max}]"
        else:
            hw_str = "n/a"
        json_sch = (
            f"{_fmt_pct(s.json_parse_error_rate)}/{_fmt_pct(s.schema_error_rate)}"
            if s.is_llm_agent
            else "n/a"
        )
        dec = s.decision_latency_ms
        dec_str = f"{dec.mean_ms:.2f}/{dec.p50_ms:.2f}/{dec.p95_ms:.2f}"
        rows.append(
            [
                s.agent_name,
                str(s.num_games),
                _fmt_pct(s.win_rate),
                turns_str,
                hw_str,
                _fmt_pct(s.pre_masking_illegal_rate),
                json_sch,
                _fmt_pct(s.retry_rate),
                _fmt_pct(s.fallback_rate),
                f"{s.avg_latency_per_turn_ms:.2f}",
                dec_str,
                f"{s.invariant_violations}/{s.stalled_games}/{s.exceptions}",
            ]
        )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * w for w in widths)
    body_lines = [
        " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(r))
        for r in rows
    ]

    lines = [header_line, sep_line, *body_lines]
    # Include defeat breakdown lines for readability.
    for s in summaries:
        if s.defeats_by_outcome:
            breakdown = ", ".join(
                f"{k}={v}" for k, v in s.defeats_by_outcome.items()
            )
            lines.append(f"Defeats ({s.agent_name}): {breakdown}")
    return "\n".join(lines)


_ENGINE_DIST_NAME = "astro-knights-engine"
_AGENT_DIST_NAME = "astro-knights-agent"
_ENGINE_REQ_NAME_RE = re.compile(
    r"^astro[-_]knights[-_]engine(?:\s|\[|@|;|$)", re.IGNORECASE
)
_GIT_REF_RE = re.compile(r"git\+[^;\s]+@([0-9A-Za-z._/\-]+)")


def _parse_pinned_ref_from_requires(requires: Sequence[str] | None) -> tuple[str | None, str | None]:
    """Extract ``(source_url, ref)`` for ``astro-knights-engine`` from ``Requires-Dist``."""
    if not requires:
        return None, None
    for req in requires:
        normalized = req.strip()
        if not _ENGINE_REQ_NAME_RE.match(normalized):
            continue
        match = _GIT_REF_RE.search(normalized)
        if match:
            url_part = normalized.split("@", 1)[1].split(";", 1)[0].strip()
            return url_part, match.group(1)
    return None, None


def get_engine_info() -> dict[str, Any]:
    """Return installed version and pinned/source ref metadata for ``astro-knights-engine``."""
    version: str | None = None
    installed_commit: str | None = None
    source_url: str | None = None
    editable = False

    try:
        engine_dist = importlib.metadata.distribution(_ENGINE_DIST_NAME)
        version = engine_dist.version
        raw_direct_url = engine_dist.read_text("direct_url.json")
        if raw_direct_url:
            direct_url = json.loads(raw_direct_url)
            if isinstance(direct_url, dict):
                raw_url = direct_url.get("url")
                if isinstance(raw_url, str):
                    source_url = raw_url
                dir_info = direct_url.get("dir_info")
                if isinstance(dir_info, dict):
                    editable = bool(dir_info.get("editable", False))
                vcs_info = direct_url.get("vcs_info")
                if isinstance(vcs_info, dict):
                    commit_id = vcs_info.get("commit_id")
                    if isinstance(commit_id, str) and commit_id:
                        installed_commit = commit_id
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError, OSError):
        pass

    pinned_url: str | None = None
    pinned_ref: str | None = None
    try:
        agent_dist = importlib.metadata.distribution(_AGENT_DIST_NAME)
        pinned_url, pinned_ref = _parse_pinned_ref_from_requires(agent_dist.requires)
    except importlib.metadata.PackageNotFoundError:
        pass

    return {
        "package": _ENGINE_DIST_NAME,
        "version": version,
        "pinned_ref": pinned_ref,
        "pinned_url": pinned_url,
        "installed_commit": installed_commit,
        "source_url": source_url,
        "editable": editable,
    }


def build_comparison_report(
    summaries: Sequence[EvalSummary],
    *,
    created_at_utc: str | None = None,
    engine_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a machine-readable JSON comparison report from ``summaries``."""
    first = summaries[0] if summaries else None
    resolved_engine = engine_info if engine_info is not None else get_engine_info()
    report: dict[str, Any] = {
        "schema_version": "1",
        "engine": resolved_engine,
        "seed_set": first.seed_set if first is not None else "none",
        "seed_suite_version": first.seed_suite_version
        if first is not None
        else SEED_SUITE_VERSION,
        "num_seeds": len(first.seeds) if first is not None else 0,
        "seeds": list(first.seeds) if first is not None else [],
        "agents": [s.to_dict() for s in summaries],
    }
    if created_at_utc is not None:
        report["created_at_utc"] = created_at_utc
    return report


def write_eval_artifacts(
    results: Sequence[EvalRunResult],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write ``summary.json``, ``games.jsonl``, and ``turns.jsonl`` to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "summary.json"
    games_path = out / "games.jsonl"
    turns_path = out / "turns.jsonl"

    created_at = datetime.now(timezone.utc).isoformat()
    report = build_comparison_report(
        [r.summary for r in results],
        created_at_utc=created_at,
    )
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with games_path.open("w", encoding="utf-8") as gf:
        for res in results:
            for game in res.games:
                gf.write(json.dumps(game.to_dict()) + "\n")

    with turns_path.open("w", encoding="utf-8") as tf:
        for res in results:
            for turn in res.turns:
                tf.write(json.dumps(turn.to_dict()) + "\n")

    return {
        "summary": summary_path,
        "games": games_path,
        "turns": turns_path,
    }
