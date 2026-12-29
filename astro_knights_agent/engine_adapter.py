"""Thin adapter around ``astro_knights_engine`` with forced-step auto-advancement.

Keeps all rules enforcement, state transitions, and legality checks strictly
inside ``astro_knights_engine`` while allowing agent loops to skip deterministic
single-action phases (such as ``TURN_ORDER_DRAW``, ``BOSS_MAIN``, ``BOSS_DRAW``,
and single-option ``pending_resolution`` states) without spending an LLM call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from astro_knights_engine import (
    Action,
    Agent,
    GameOutcome,
    GameState,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
)

FORCED_SINGLE_ACTION_PHASES: frozenset[TurnPhase] = frozenset(
    {
        TurnPhase.TURN_ORDER_DRAW,
        TurnPhase.BOSS_MAIN,
        TurnPhase.BOSS_DRAW,
    }
)


@dataclass(frozen=True, slots=True)
class ForcedStep:
    """Record of an engine transition auto-advanced without consulting an agent."""

    phase: TurnPhase
    action: Action
    pending_kind: str | None = None


@dataclass(frozen=True, slots=True)
class AdvanceResult:
    """Result of advancing past consecutive forced single-action steps."""

    state: GameState
    legal_actions: tuple[Action, ...]
    forced_steps: tuple[ForcedStep, ...]


@dataclass(frozen=True, slots=True)
class RunResult:
    """Summary of a single game executed through ``EngineAdapter.run_game``."""

    seed: int
    agent_name: str
    final_state: GameState
    outcome: GameOutcome
    turns: int
    agent_decisions: int
    forced_actions: int
    total_steps: int
    stalled: bool


def is_forced_step(
    state: GameState,
    legal_actions: Sequence[Action],
    *,
    auto_advance_single_action: bool = True,
) -> bool:
    """Return True when ``state`` has a single action that can auto-advance.

    Always returns True for single-action ``TURN_ORDER_DRAW``, ``BOSS_MAIN``,
    ``BOSS_DRAW``, and 1-option ``pending_resolution`` states. When
    ``auto_advance_single_action`` is True (the default), any other in-progress
    state with exactly one legal action is also treated as forced.
    """
    if state.outcome != GameOutcome.IN_PROGRESS or len(legal_actions) != 1:
        return False
    if state.pending_resolution is not None:
        return True
    if state.phase in FORCED_SINGLE_ACTION_PHASES:
        return True
    return auto_advance_single_action


def advance_forced_steps(
    state: GameState,
    *,
    auto_advance_single_action: bool = True,
    max_forced_steps: int = 100,
) -> AdvanceResult:
    """Auto-advance ``state`` until a decision point or terminal state is reached.

    Raises ``RuntimeError`` if more than ``max_forced_steps`` consecutive forced
    steps are executed without reaching a decision point or terminal state.
    """
    if max_forced_steps < 0:
        raise ValueError(f"max_forced_steps must be non-negative, got {max_forced_steps}")

    current = state
    forced_steps: list[ForcedStep] = []

    while True:
        legal = get_legal_actions(current)
        if not is_forced_step(
            current,
            legal,
            auto_advance_single_action=auto_advance_single_action,
        ):
            return AdvanceResult(
                state=current,
                legal_actions=tuple(legal),
                forced_steps=tuple(forced_steps),
            )
        if len(forced_steps) >= max_forced_steps:
            raise RuntimeError(
                f"Exceeded max_forced_steps={max_forced_steps} at phase={current.phase.value!r}"
            )
        action = legal[0]
        pending_kind = (
            current.pending_resolution.kind
            if current.pending_resolution is not None
            else None
        )
        forced_steps.append(
            ForcedStep(
                phase=current.phase,
                action=action,
                pending_kind=pending_kind,
            )
        )
        current = apply_action(current, action.action_id)


class EngineAdapter:
    """Thin runner wrapper over ``astro_knights_engine`` for agent execution."""

    def __init__(
        self,
        *,
        auto_advance_forced: bool = True,
        auto_advance_single_action: bool = True,
        max_forced_steps: int = 100,
    ) -> None:
        if max_forced_steps < 0:
            raise ValueError(f"max_forced_steps must be non-negative, got {max_forced_steps}")
        self.auto_advance_forced = auto_advance_forced
        self.auto_advance_single_action = auto_advance_single_action
        self.max_forced_steps = max_forced_steps

    def initial_state(self, rng_seed: int = 0) -> GameState:
        """Build the deterministic initial solo MVP game state."""
        return build_initial_mvp_state(rng_seed=rng_seed)

    def legal_actions(self, state: GameState) -> list[Action]:
        """Return legal actions for ``state`` from the rules engine."""
        return get_legal_actions(state)

    def step(self, state: GameState, action_id: str) -> GameState:
        """Apply ``action_id`` to ``state`` using the rules engine."""
        return apply_action(state, action_id)

    def is_forced_step(self, state: GameState, legal_actions: Sequence[Action]) -> bool:
        """Return whether ``state`` should be auto-advanced under this adapter's settings."""
        if not self.auto_advance_forced:
            return False
        return is_forced_step(
            state,
            legal_actions,
            auto_advance_single_action=self.auto_advance_single_action,
        )

    def advance(
        self,
        state: GameState,
        *,
        max_forced_steps: int | None = None,
    ) -> AdvanceResult:
        """Advance past forced steps when ``auto_advance_forced`` is enabled."""
        if not self.auto_advance_forced:
            return AdvanceResult(
                state=state,
                legal_actions=tuple(self.legal_actions(state)),
                forced_steps=(),
            )
        limit = self.max_forced_steps if max_forced_steps is None else max_forced_steps
        return advance_forced_steps(
            state,
            auto_advance_single_action=self.auto_advance_single_action,
            max_forced_steps=limit,
        )

    def run_game(
        self,
        agent: Agent,
        *,
        seed: int = 0,
        max_steps: int = 1000,
    ) -> RunResult:
        """Run a single deterministic solo game with ``agent``."""
        if max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {max_steps}")

        state = self.initial_state(rng_seed=seed)
        agent_decisions = 0
        forced_actions = 0
        consecutive_forced = 0
        stalled = False

        while state.outcome == GameOutcome.IN_PROGRESS:
            if agent_decisions + forced_actions >= max_steps:
                stalled = True
                break

            legal = self.legal_actions(state)
            if not legal:
                stalled = True
                break

            if self.is_forced_step(state, legal):
                if consecutive_forced >= self.max_forced_steps:
                    raise RuntimeError(
                        f"Exceeded max_forced_steps={self.max_forced_steps} at phase={state.phase.value!r}"
                    )
                state = self.step(state, legal[0].action_id)
                forced_actions += 1
                consecutive_forced += 1
                continue

            consecutive_forced = 0
            action_id = agent.select_action(state, legal)
            state = self.step(state, action_id)
            agent_decisions += 1

        return RunResult(
            seed=seed,
            agent_name=agent.name,
            final_state=state,
            outcome=state.outcome,
            turns=state.turn_number,
            agent_decisions=agent_decisions,
            forced_actions=forced_actions,
            total_steps=agent_decisions + forced_actions,
            stalled=stalled,
        )
