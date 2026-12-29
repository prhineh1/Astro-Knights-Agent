"""Unit tests for package setup and the astro_knights_engine adapter."""

from __future__ import annotations

from dataclasses import replace
import unittest

from astro_knights_engine import (
    Action,
    Agent,
    GameOutcome,
    GameState,
    HeuristicAgent,
    PendingOption,
    PendingResolution,
    RandomAgent,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
)

import astro_knights_agent
from astro_knights_agent import (
    FORCED_SINGLE_ACTION_PHASES,
    EngineAdapter,
    advance_forced_steps,
    is_forced_step,
)


class _RecordingAgent:
    """Agent wrapper that records every state/legal-action pair passed to it."""

    def __init__(self, inner: Agent) -> None:
        self.inner = inner
        self.name = f"recording-{inner.name}"
        self.seen_phases: list[TurnPhase] = []
        self.seen_non_pending_phases: list[TurnPhase] = []
        self.seen_legal_counts: list[int] = []
        self.seen_pending_counts: list[int] = []

    def select_action(self, state: GameState, legal_actions: list[Action]) -> str:
        self.seen_phases.append(state.phase)
        self.seen_legal_counts.append(len(legal_actions))
        if state.pending_resolution is not None:
            self.seen_pending_counts.append(len(state.pending_resolution.options))
        else:
            self.seen_non_pending_phases.append(state.phase)
        return self.inner.select_action(state, legal_actions)


class TestEngineAdapter(unittest.TestCase):
    def test_package_import_and_engine_compatibility(self) -> None:
        self.assertTrue(astro_knights_agent.__version__)
        adapter = EngineAdapter()

        state = adapter.initial_state(rng_seed=42)
        direct_state = build_initial_mvp_state(rng_seed=42)
        self.assertEqual(state, direct_state)

        legal = adapter.legal_actions(state)
        self.assertEqual(legal, get_legal_actions(direct_state))
        self.assertEqual(len(legal), 1)

        next_state = adapter.step(state, legal[0].action_id)
        self.assertEqual(next_state, apply_action(direct_state, legal[0].action_id))

    def test_deterministic_seeded_stepping(self) -> None:
        adapter = EngineAdapter()
        run_a = adapter.run_game(HeuristicAgent(), seed=7)
        run_b = adapter.run_game(HeuristicAgent(), seed=7)

        self.assertFalse(run_a.stalled)
        self.assertEqual(run_a.outcome, run_b.outcome)
        self.assertEqual(run_a.turns, run_b.turns)
        self.assertEqual(run_a.agent_decisions, run_b.agent_decisions)
        self.assertEqual(run_a.forced_actions, run_b.forced_actions)
        self.assertEqual(run_a.total_steps, run_b.total_steps)
        self.assertEqual(run_a.final_state, run_b.final_state)

    def test_complete_solo_games_with_baseline_agents(self) -> None:
        adapter = EngineAdapter()
        for agent in (HeuristicAgent(), RandomAgent(seed=3)):
            with self.subTest(agent=agent.name):
                result = adapter.run_game(agent, seed=3)
                self.assertFalse(result.stalled)
                self.assertNotEqual(result.outcome, GameOutcome.IN_PROGRESS)
                self.assertEqual(result.final_state.phase, TurnPhase.GAME_OVER)
                self.assertEqual(
                    result.total_steps,
                    result.agent_decisions + result.forced_actions,
                )
                self.assertGreater(result.agent_decisions, 0)
                self.assertGreater(result.forced_actions, 0)

    def test_forced_phase_auto_advance_from_initial_state(self) -> None:
        adapter = EngineAdapter()
        initial = adapter.initial_state(rng_seed=1)
        self.assertEqual(initial.phase, TurnPhase.TURN_ORDER_DRAW)

        adv = adapter.advance(initial)
        self.assertGreaterEqual(len(adv.forced_steps), 1)
        self.assertEqual(adv.forced_steps[0].phase, TurnPhase.TURN_ORDER_DRAW)
        self.assertEqual(adv.forced_steps[0].action.action_id, "draw_turn_order")
        # When advancing stops inside a Boss phase, it must be for a multi-option pending_resolution.
        if adv.state.phase in FORCED_SINGLE_ACTION_PHASES:
            self.assertIsNotNone(adv.state.pending_resolution)
        self.assertGreater(len(adv.legal_actions), 1)

    def test_auto_advance_skips_forced_phases_without_changing_game(self) -> None:
        auto_agent = _RecordingAgent(HeuristicAgent())
        manual_agent = _RecordingAgent(HeuristicAgent())

        auto_result = EngineAdapter(auto_advance_forced=True).run_game(auto_agent, seed=5)
        manual_result = EngineAdapter(auto_advance_forced=False).run_game(manual_agent, seed=5)

        self.assertFalse(auto_result.stalled)
        self.assertFalse(manual_result.stalled)
        self.assertEqual(auto_result.final_state, manual_result.final_state)
        self.assertEqual(auto_result.total_steps, manual_result.total_steps)
        self.assertEqual(manual_result.forced_actions, 0)
        self.assertGreater(auto_result.forced_actions, 0)
        self.assertLess(auto_result.agent_decisions, manual_result.agent_decisions)

        for phase in FORCED_SINGLE_ACTION_PHASES:
            self.assertIn(phase, manual_agent.seen_non_pending_phases)
            self.assertNotIn(phase, auto_agent.seen_non_pending_phases)

        self.assertTrue(all(count > 1 for count in auto_agent.seen_legal_counts))
        self.assertTrue(all(count > 1 for count in auto_agent.seen_pending_counts))

    def test_single_option_pending_resolution_auto_advances(self) -> None:
        base_state = build_initial_mvp_state(rng_seed=1)
        after_draw = apply_action(base_state, "draw_turn_order")
        # Advance to a multi-option player decision point (no forced phase right after).
        while after_draw.phase != TurnPhase.PLAYER_MAIN:
            legal_step = get_legal_actions(after_draw)
            after_draw = apply_action(after_draw, legal_step[0].action_id)
        pending = PendingResolution(
            decision_id="test:single_option",
            set_id=after_draw.core_set_id,
            source_id="test_source",
            prompt="Single forced option",
            kind="test_forced_pending",
            return_phase=after_draw.phase,
            options=(PendingOption(option_id="test:skip", label="Continue", kind="skip"),),
        )
        state = replace(after_draw, pending_resolution=pending)
        legal = get_legal_actions(state)

        self.assertEqual(len(legal), 1)
        self.assertTrue(is_forced_step(state, legal, auto_advance_single_action=False))

        adv = advance_forced_steps(state, auto_advance_single_action=False)
        self.assertEqual(len(adv.forced_steps), 1)
        self.assertEqual(adv.forced_steps[0].pending_kind, "test_forced_pending")
        self.assertEqual(adv.forced_steps[0].action.action_id, "test:skip")
        self.assertIsNone(adv.state.pending_resolution)
        self.assertEqual(adv.state.phase, after_draw.phase)

    def test_auto_advance_single_action_flag_controls_player_phase(self) -> None:
        # Advance to a PLAYER_MAIN state and keep only end_main_phase legal.
        adapter = EngineAdapter(auto_advance_forced=True, auto_advance_single_action=False)
        state = adapter.initial_state(rng_seed=1)
        while state.phase != TurnPhase.PLAYER_MAIN:
            legal = adapter.legal_actions(state)
            state = adapter.step(state, legal[0].action_id)

        player = replace(state.players[0], hand=(), energy=0, power=0)
        homeworld = replace(state.homeworld, power=0)
        single_action_state = replace(state, players=(player,), homeworld=homeworld)
        legal = adapter.legal_actions(single_action_state)
        self.assertEqual([a.action_id for a in legal], ["end_main_phase"])

        self.assertFalse(is_forced_step(single_action_state, legal, auto_advance_single_action=False))
        self.assertTrue(is_forced_step(single_action_state, legal, auto_advance_single_action=True))

    def test_max_steps_marks_game_stalled(self) -> None:
        adapter = EngineAdapter()
        result = adapter.run_game(HeuristicAgent(), seed=1, max_steps=1)
        self.assertTrue(result.stalled)
        self.assertEqual(result.outcome, GameOutcome.IN_PROGRESS)
        self.assertEqual(result.total_steps, 1)

    def test_adapter_respects_auto_advance_forced_false(self) -> None:
        adapter = EngineAdapter(auto_advance_forced=False)
        initial = adapter.initial_state(rng_seed=1)
        legal = adapter.legal_actions(initial)

        self.assertTrue(is_forced_step(initial, legal))
        self.assertFalse(adapter.is_forced_step(initial, legal))

        adv = adapter.advance(initial)
        self.assertEqual(adv.state, initial)
        self.assertEqual(adv.legal_actions, tuple(legal))
        self.assertEqual(adv.forced_steps, ())

    def test_max_forced_steps_guards(self) -> None:
        initial = build_initial_mvp_state(rng_seed=1)

        with self.assertRaises(ValueError):
            advance_forced_steps(initial, max_forced_steps=-1)
        with self.assertRaises(ValueError):
            EngineAdapter(max_forced_steps=-1)

        with self.assertRaises(RuntimeError):
            advance_forced_steps(initial, max_forced_steps=0)
        with self.assertRaises(RuntimeError):
            EngineAdapter(max_forced_steps=0).run_game(HeuristicAgent(), seed=1)


if __name__ == "__main__":
    unittest.main()
