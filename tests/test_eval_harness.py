"""Unit tests for fixed-seed suites, evaluation harness, reporting, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from astro_knights_engine import GameOutcome, HeuristicAgent, RandomAgent

from astro_knights_agent import (
    SEED_SUITE_VERSION,
    SEED_SUITES,
    GameEvalRecord,
    LLMAgent,
    LLMClientError,
    LLMResponse,
    MockLLMClient,
    TokenUsage,
    TurnTraceRecord,
    build_agent_factory,
    build_comparison_report,
    compare_agents,
    compute_latency_stats,
    evaluate_agent,
    format_comparison_table,
    get_engine_info,
    get_seed_suite,
    resolve_seeds,
    summarize_eval_results,
    write_eval_artifacts,
)
from astro_knights_agent.eval_harness import _parse_pinned_ref_from_requires
from scripts import run_eval


def _make_game_record(
    *,
    seed: int,
    agent_name: str = "test-agent",
    is_llm_agent: bool = False,
    outcome: str = GameOutcome.VICTORY.value,
    turns: int = 10,
    agent_decisions: int = 20,
    forced_actions: int = 15,
    stalled: bool = False,
    invariant_violations: int = 0,
    error: str | None = None,
    final_homeworld_health: int = 18,
    decision_latency_ms_total: float = 200.0,
    pre_masking_legal_count: int = 0,
    pre_masking_illegal_count: int = 0,
    json_parse_error_count: int = 0,
    schema_invalid_count: int = 0,
    illegal_action_id_count: int = 0,
    client_error_count: int = 0,
    retried_decisions: int = 0,
    total_retries: int = 0,
    retry_recovered_count: int = 0,
    fallback_count: int = 0,
    token_usage: TokenUsage | None = None,
    truncated_count: int = 0,
) -> GameEvalRecord:
    won = (
        not stalled
        and error is None
        and invariant_violations == 0
        and outcome == GameOutcome.VICTORY.value
    )
    return GameEvalRecord(
        seed=seed,
        agent_name=agent_name,
        agent_type="TestAgent",
        is_llm_agent=is_llm_agent,
        outcome=outcome,
        won=won,
        turns=turns,
        agent_decisions=agent_decisions,
        forced_actions=forced_actions,
        total_steps=agent_decisions + forced_actions,
        stalled=stalled,
        invariant_violations=invariant_violations,
        error=error,
        final_phase="game_over" if outcome != GameOutcome.IN_PROGRESS.value else "player_main",
        final_boss_health=0 if won else 12,
        final_boss_level=3 if won else 2,
        final_homeworld_health=final_homeworld_health,
        final_player_health=7,
        final_droid_count=2,
        decision_latency_ms_total=decision_latency_ms_total,
        avg_decision_latency_ms=(
            decision_latency_ms_total / agent_decisions if agent_decisions else 0.0
        ),
        avg_latency_per_turn_ms=decision_latency_ms_total / max(turns, 1),
        pre_masking_legal_count=pre_masking_legal_count,
        pre_masking_illegal_count=pre_masking_illegal_count,
        json_parse_error_count=json_parse_error_count,
        schema_invalid_count=schema_invalid_count,
        illegal_action_id_count=illegal_action_id_count,
        client_error_count=client_error_count,
        retried_decisions=retried_decisions,
        total_retries=total_retries,
        retry_recovered_count=retry_recovered_count,
        fallback_count=fallback_count,
        token_usage=token_usage,
        truncated_count=truncated_count,
    )


class TestSeedSuites(unittest.TestCase):
    def test_suites_versioned_and_disjoint(self) -> None:
        self.assertEqual(SEED_SUITE_VERSION, "v1")
        smoke = get_seed_suite("smoke")
        dev = get_seed_suite("dev")
        eval_suite = get_seed_suite("eval")

        self.assertEqual(len(smoke.seeds), 5)
        self.assertEqual(len(dev.seeds), 20)
        self.assertEqual(len(eval_suite.seeds), 50)
        self.assertTrue(set(smoke.seeds).issubset(set(dev.seeds)))
        self.assertTrue(set(dev.seeds).isdisjoint(set(eval_suite.seeds)))
        self.assertEqual(set(SEED_SUITES), {"smoke", "dev", "eval"})

        for suite in SEED_SUITES.values():
            self.assertEqual(len(suite.seeds), len(set(suite.seeds)))
            self.assertEqual(suite.version, SEED_SUITE_VERSION)

    def test_resolve_seeds_variants_and_errors(self) -> None:
        name, seeds = resolve_seeds()
        self.assertEqual(name, "dev")
        self.assertEqual(seeds, get_seed_suite("dev").seeds)

        name, seeds = resolve_seeds(seed_set="SMOKE")
        self.assertEqual(name, "smoke")
        self.assertEqual(seeds, get_seed_suite("smoke").seeds)

        name, seeds = resolve_seeds(seeds=[7, 3, 9])
        self.assertEqual(name, "custom")
        self.assertEqual(seeds, (7, 3, 9))

        with self.assertRaises(ValueError):
            resolve_seeds(seed_set="dev", seeds=[1, 2])
        with self.assertRaises(ValueError):
            resolve_seeds(seed_set="nonexistent")
        with self.assertRaises(ValueError):
            resolve_seeds(seeds=[])
        with self.assertRaises(ValueError):
            resolve_seeds(seeds=[1, 1])
        with self.assertRaises(ValueError):
            resolve_seeds(seeds=[True])  # type: ignore[list-item]


class TestMetricAggregation(unittest.TestCase):
    def test_compute_latency_stats(self) -> None:
        empty = compute_latency_stats([])
        self.assertEqual(empty.count, 0)
        self.assertEqual(empty.mean_ms, 0.0)
        self.assertEqual(empty.p50_ms, 0.0)
        self.assertEqual(empty.p95_ms, 0.0)

        single = compute_latency_stats([42.5])
        self.assertEqual(single.count, 1)
        self.assertEqual(single.mean_ms, 42.5)
        self.assertEqual(single.p50_ms, 42.5)
        self.assertEqual(single.p95_ms, 42.5)

        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(stats.count, 5)
        self.assertAlmostEqual(stats.mean_ms, 30.0)
        self.assertAlmostEqual(stats.p50_ms, 30.0)
        self.assertAlmostEqual(stats.p95_ms, 48.0)
        self.assertAlmostEqual(stats.min_ms, 10.0)
        self.assertAlmostEqual(stats.max_ms, 50.0)

    def test_summarize_eval_results_wins_losses_hw_hp_and_failures(self) -> None:
        games = [
            _make_game_record(
                seed=1,
                outcome=GameOutcome.VICTORY.value,
                turns=10,
                final_homeworld_health=20,
                decision_latency_ms_total=100.0,
            ),
            _make_game_record(
                seed=2,
                outcome=GameOutcome.VICTORY.value,
                turns=14,
                final_homeworld_health=12,
                decision_latency_ms_total=280.0,
            ),
            _make_game_record(
                seed=3,
                outcome=GameOutcome.DEFEAT_HOMEWORLD.value,
                turns=16,
                final_homeworld_health=0,
                decision_latency_ms_total=160.0,
            ),
            _make_game_record(
                seed=4,
                outcome=GameOutcome.DEFEAT_SPECIAL_CONDITION.value,
                turns=12,
                final_homeworld_health=15,
                decision_latency_ms_total=120.0,
            ),
            _make_game_record(
                seed=5,
                outcome=GameOutcome.IN_PROGRESS.value,
                turns=8,
                stalled=True,
                error="Stalled: max_steps",
                decision_latency_ms_total=80.0,
            ),
            _make_game_record(
                seed=6,
                outcome=GameOutcome.IN_PROGRESS.value,
                turns=5,
                invariant_violations=1,
                error="InvariantViolation: bad card count",
                decision_latency_ms_total=50.0,
            ),
            _make_game_record(
                seed=7,
                outcome=GameOutcome.IN_PROGRESS.value,
                turns=3,
                error="RuntimeError: boom",
                decision_latency_ms_total=30.0,
            ),
        ]

        summary = summarize_eval_results(games, seed_set="dev")
        self.assertEqual(summary.num_games, 7)
        self.assertEqual(summary.wins, 2)
        self.assertEqual(summary.losses, 2)
        self.assertAlmostEqual(summary.win_rate, 2 / 7)
        self.assertEqual(
            summary.defeats_by_outcome,
            {
                GameOutcome.DEFEAT_HOMEWORLD.value: 1,
                GameOutcome.DEFEAT_SPECIAL_CONDITION.value: 1,
            },
        )
        self.assertAlmostEqual(summary.avg_turns, (10 + 14 + 16 + 12 + 8 + 5 + 3) / 7)
        self.assertAlmostEqual(summary.avg_turns_to_win or 0.0, 12.0)
        self.assertAlmostEqual(summary.avg_turns_to_loss or 0.0, 14.0)
        self.assertEqual(summary.min_turns, 3)
        self.assertEqual(summary.max_turns, 16)
        self.assertEqual(summary.homeworld_hp_on_wins.count, 2)
        self.assertAlmostEqual(summary.homeworld_hp_on_wins.mean or 0.0, 16.0)
        self.assertEqual(summary.homeworld_hp_on_wins.min, 12)
        self.assertEqual(summary.homeworld_hp_on_wins.max, 20)
        self.assertEqual(summary.invariant_violations, 1)
        self.assertEqual(summary.stalled_games, 1)
        self.assertEqual(summary.exceptions, 1)
        self.assertEqual(len(summary.failure_details), 3)
        self.assertFalse(summary.is_llm_agent)
        self.assertIsNone(summary.pre_masking_illegal_rate)
        self.assertAlmostEqual(summary.avg_latency_per_turn_ms, 820.0 / 68.0)

    def test_summarize_eval_results_zero_wins(self) -> None:
        games = [
            _make_game_record(
                seed=1,
                outcome=GameOutcome.DEFEAT_HOMEWORLD.value,
                turns=11,
                final_homeworld_health=0,
            ),
        ]
        summary = summarize_eval_results(games)
        self.assertEqual(summary.wins, 0)
        self.assertIsNone(summary.avg_turns_to_win)
        self.assertAlmostEqual(summary.avg_turns_to_loss or 0.0, 11.0)
        self.assertEqual(summary.homeworld_hp_on_wins.count, 0)
        self.assertIsNone(summary.homeworld_hp_on_wins.mean)
        self.assertIsNone(summary.homeworld_hp_on_wins.min)
        self.assertIsNone(summary.homeworld_hp_on_wins.max)

    def test_summarize_eval_results_llm_fallback_without_traces(self) -> None:
        games = [
            _make_game_record(
                seed=1,
                is_llm_agent=True,
                agent_decisions=5,
                pre_masking_legal_count=2,
                pre_masking_illegal_count=2,
                json_parse_error_count=1,
                schema_invalid_count=0,
                illegal_action_id_count=1,
                client_error_count=1,
                retried_decisions=2,
                total_retries=3,
                retry_recovered_count=1,
                fallback_count=1,
                token_usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
        ]
        summary = summarize_eval_results(games)
        self.assertTrue(summary.is_llm_agent)
        # Denominator for model error rates excludes the 1 client_error (4 model decisions).
        self.assertAlmostEqual(summary.pre_masking_illegal_rate or 0.0, 2 / 4)
        self.assertAlmostEqual(summary.json_parse_error_rate or 0.0, 1 / 4)
        self.assertAlmostEqual(summary.schema_error_rate or 0.0, 0.0)
        self.assertAlmostEqual(summary.illegal_action_id_rate or 0.0, 1 / 4)
        self.assertEqual(summary.client_error_count, 1)
        self.assertAlmostEqual(summary.retry_rate or 0.0, 2 / 5)
        self.assertAlmostEqual(summary.fallback_rate or 0.0, 1 / 5)
        assert summary.llm_telemetry is not None
        self.assertEqual(summary.llm_telemetry.total_tokens, 120)

    def test_summarize_eval_results_reasoning_tokens_and_truncation_fallback(self) -> None:
        games = [
            _make_game_record(
                seed=1,
                is_llm_agent=True,
                agent_decisions=4,
                pre_masking_legal_count=2,
                pre_masking_illegal_count=2,
                json_parse_error_count=1,
                truncated_count=1,
                token_usage=TokenUsage(
                    prompt_tokens=100,
                    completion_tokens=80,
                    total_tokens=180,
                    reasoning_tokens=55,
                ),
            ),
            _make_game_record(
                seed=2,
                is_llm_agent=True,
                agent_decisions=2,
                pre_masking_legal_count=1,
                pre_masking_illegal_count=1,
                truncated_count=1,
                token_usage=TokenUsage(
                    prompt_tokens=50,
                    completion_tokens=40,
                    total_tokens=90,
                    reasoning_tokens=25,
                ),
            ),
        ]
        summary = summarize_eval_results(games)
        assert summary.llm_telemetry is not None
        self.assertEqual(summary.llm_telemetry.truncated_count, 2)
        self.assertEqual(summary.llm_telemetry.json_parse_error_count, 1)
        self.assertEqual(summary.llm_telemetry.total_reasoning_tokens, 80)
        self.assertEqual(summary.llm_telemetry.total_tokens, 270)

    def test_summarize_eval_results_per_turn_latency_from_turns(self) -> None:
        games = [
            _make_game_record(seed=1, turns=2, decision_latency_ms_total=150.0),
            _make_game_record(seed=2, turns=1, decision_latency_ms_total=50.0),
        ]

        def _turn(seed: int, step_index: int, turn: int, latency_ms: float) -> TurnTraceRecord:
            return TurnTraceRecord(
                seed=seed,
                agent_name="test-agent",
                step_index=step_index,
                turn=turn,
                phase="player_main",
                pending_kind=None,
                legal_action_count=2,
                prompt_action_count=None,
                state_summary={},
                raw_output=None,
                reasoning=None,
                chosen_action_id="a",
                chosen_action_label=None,
                chosen_action_number=None,
                json_parse_ok=None,
                schema_valid=None,
                pre_masking_legal=None,
                initial_error=None,
                initial_client_error=False,
                retry_count=0,
                used_fallback=False,
                latency_ms=latency_ms,
                initial_latency_ms=None,
                token_usage=None,
                outcome=GameOutcome.VICTORY.value,
            )

        # Turn totals: (seed=1, turn=1) -> 130ms, (seed=1, turn=2) -> 20ms, (seed=2, turn=1) -> 50ms
        turns = [
            _turn(1, 0, 1, 100.0),
            _turn(1, 1, 1, 30.0),
            _turn(1, 2, 2, 20.0),
            _turn(2, 0, 1, 50.0),
        ]
        summary = summarize_eval_results(games, turns=turns)
        self.assertEqual(summary.latency_per_turn_ms.count, 3)
        self.assertAlmostEqual(summary.latency_per_turn_ms.mean_ms, 200.0 / 3)
        self.assertAlmostEqual(summary.latency_per_turn_ms.p50_ms, 50.0)
        self.assertAlmostEqual(summary.latency_per_turn_ms.min_ms, 20.0)
        self.assertAlmostEqual(summary.latency_per_turn_ms.max_ms, 130.0)
        self.assertAlmostEqual(summary.avg_latency_per_turn_ms, 200.0 / 3)


class TestEvalHarnessExecution(unittest.TestCase):
    def test_compare_random_and_heuristic_and_write_artifacts(self) -> None:
        seeds = (101, 102)
        results = compare_agents(
            [
                ("random", lambda s: RandomAgent(seed=s, name="random"), None),
                ("heuristic", lambda s: HeuristicAgent(name="heuristic"), None),
            ],
            seeds,
            seed_set="custom",
            max_steps=1000,
            verify_invariants=True,
        )
        self.assertEqual(len(results), 2)
        for res in results:
            self.assertEqual(res.summary.num_games, 2)
            self.assertEqual(res.summary.invariant_violations, 0)
            self.assertEqual(res.summary.exceptions, 0)
            self.assertEqual(res.summary.stalled_games, 0)
            self.assertEqual(len(res.games), 2)
            self.assertGreater(len(res.turns), 0)
            # Every turn record carries the final outcome of its game.
            outcomes_by_seed = {g.seed: g.outcome for g in res.games}
            for t in res.turns:
                self.assertEqual(t.outcome, outcomes_by_seed[t.seed])
                self.assertIn("boss_health", t.state_summary)
                self.assertIn("market", t.state_summary)

        table = format_comparison_table([r.summary for r in results])
        self.assertIn("random", table)
        self.assertIn("heuristic", table)
        self.assertIn("Win%", table)
        self.assertIn("Illegal%", table)
        self.assertIn("Lat/Dec mean/p50/p95(ms)", table)

        report = build_comparison_report([r.summary for r in results])
        self.assertEqual(report["num_seeds"], 2)
        self.assertEqual(report["seeds"], [101, 102])
        self.assertEqual(len(report["agents"]), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_eval_artifacts(results, tmpdir)
            self.assertTrue(paths["summary"].exists())
            self.assertTrue(paths["games"].exists())
            self.assertTrue(paths["turns"].exists())

            loaded_summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
            self.assertIn("created_at_utc", loaded_summary)
            self.assertIn("engine", loaded_summary)
            self.assertEqual(loaded_summary["engine"]["package"], "astro-knights-engine")
            self.assertEqual(len(loaded_summary["agents"]), 2)

            game_lines = [
                json.loads(line)
                for line in paths["games"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(game_lines), 4)

            turn_lines = [
                json.loads(line)
                for line in paths["turns"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            expected_turns = sum(len(r.turns) for r in results)
            self.assertEqual(len(turn_lines), expected_turns)

    def test_llm_agent_pre_masking_telemetry_and_traces(self) -> None:
        # Script a sequence covering:
        # 1. Valid JSON (latency 10ms)
        # 2. Malformed JSON -> retry succeeds (latency 20ms + 5ms = 25ms)
        # 3. Schema-invalid (missing reasoning) -> retry succeeds (15ms + 5ms = 20ms)
        # 4. Illegal action_id (999) -> retry fails -> fallback (12ms + 8ms = 20ms)
        # 5. Client error -> retry succeeds (excluded from illegal rate denominator)
        script = [
            LLMResponse(
                raw_text='{"action_id": 1, "reasoning": "pick first"}',
                latency_ms=10.0,
                token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="mock-model",
            ),
            LLMResponse(raw_text="{bad json", latency_ms=20.0),
            LLMResponse(
                raw_text='{"action_id": 1, "reasoning": "recovered json"}',
                latency_ms=5.0,
            ),
            LLMResponse(raw_text='{"action_id": 1}', latency_ms=15.0),
            LLMResponse(
                raw_text='{"action_id": 1, "reasoning": "recovered schema"}',
                latency_ms=5.0,
            ),
            LLMResponse(
                raw_text='{"action_id": 999, "reasoning": "out of range"}',
                latency_ms=12.0,
            ),
            LLMResponse(
                raw_text='{"action_id": 999, "reasoning": "still out of range"}',
                latency_ms=8.0,
            ),
            LLMClientError("transient 503"),
            LLMResponse(
                raw_text='{"action_id": 1, "reasoning": "recovered after outage"}',
                latency_ms=7.0,
            ),
        ]
        client = MockLLMClient(script)
        name, factory, model_label = build_agent_factory(
            "llm",
            model="mock-model",
            max_retries=1,
            client=client,
        )
        self.assertEqual(name, "llm:mock-model")
        self.assertEqual(model_label, "mock-model")

        # Run a single game capped at 5 agent decisions (via max_steps check or custom agent).
        # Instead of guessing exact forced steps on seed 101, verify 5 decisions via a wrapper
        # that records all 5 then raises nothing—actually stop after 5 decisions using max_steps
        # by testing directly with max_steps big enough? Even cleaner: cycle=False will stop
        # with an exception on decision 6, which also verifies partial trace preservation!
        res = evaluate_agent(factory, [101], seed_set="custom", max_steps=500)
        self.assertEqual(res.summary.num_games, 1)
        self.assertTrue(res.summary.is_llm_agent)
        self.assertEqual(res.summary.exceptions, 1)  # Mock exhausted on decision 6
        self.assertEqual(len(res.turns), 5)

        # Verify raw output, reasoning, and pre-masking flags on each recorded turn.
        self.assertTrue(res.turns[0].pre_masking_legal)
        self.assertEqual(res.turns[0].raw_output, '{"action_id": 1, "reasoning": "pick first"}')
        self.assertEqual(res.turns[0].reasoning, "pick first")
        self.assertAlmostEqual(res.turns[0].latency_ms, 10.0)

        self.assertFalse(res.turns[1].json_parse_ok)
        self.assertEqual(res.turns[1].raw_output, "{bad json")
        self.assertEqual(res.turns[1].retry_count, 1)
        self.assertFalse(res.turns[1].used_fallback)
        self.assertAlmostEqual(res.turns[1].latency_ms, 25.0)

        self.assertTrue(res.turns[2].json_parse_ok)
        self.assertFalse(res.turns[2].schema_valid)
        self.assertEqual(res.turns[2].retry_count, 1)
        self.assertFalse(res.turns[2].used_fallback)

        self.assertTrue(res.turns[3].schema_valid)
        self.assertFalse(res.turns[3].pre_masking_legal)
        self.assertTrue(res.turns[3].used_fallback)
        self.assertAlmostEqual(res.turns[3].latency_ms, 20.0)

        self.assertTrue(res.turns[4].initial_client_error)
        self.assertFalse(res.turns[4].used_fallback)
        self.assertEqual(res.turns[4].retry_count, 1)

        # Model-answered decisions = 5 - 1 client error = 4.
        # Pre-masking illegal among model-answered = 3 (json + schema + illegal_id).
        self.assertAlmostEqual(res.summary.pre_masking_illegal_rate or 0.0, 3 / 4)
        self.assertAlmostEqual(res.summary.json_parse_error_rate or 0.0, 1 / 4)
        self.assertAlmostEqual(res.summary.schema_error_rate or 0.0, 1 / 4)
        self.assertAlmostEqual(res.summary.illegal_action_id_rate or 0.0, 1 / 4)
        self.assertEqual(res.summary.client_error_count, 1)
        self.assertAlmostEqual(res.summary.retry_rate or 0.0, 4 / 5)
        self.assertAlmostEqual(res.summary.fallback_rate or 0.0, 1 / 5)

        table = format_comparison_table([res.summary])
        self.assertIn("llm:mock-model", table)
        self.assertIn("75.0%", table)

    def test_eval_harness_persists_reasoning_telemetry_and_truncation(self) -> None:
        script = [
            LLMResponse(
                raw_text="",
                latency_ms=50.0,
                token_usage=TokenUsage(20, 100, 120, reasoning_tokens=100),
                finish_reason="length",
                reasoning_content="Hit max_tokens while thinking",
            ),
            LLMResponse(
                raw_text='{"action_id": 1, "reasoning": "recovered"}',
                latency_ms=15.0,
                token_usage=TokenUsage(25, 20, 45, reasoning_tokens=10),
                finish_reason="stop",
            ),
            LLMResponse(
                raw_text='```json\n{"action_id": 1, "reasoning": "fenced"}\n```',
                latency_ms=12.0,
                token_usage=TokenUsage(20, 15, 35, reasoning_tokens=5),
                finish_reason="stop",
                reasoning_content="Fenced reasoning trace",
            ),
        ]
        client = MockLLMClient(script)
        _name, factory, _model = build_agent_factory(
            "llm",
            model="thinking-mock",
            max_retries=1,
            strip_markdown_fences=True,
            client=client,
        )
        res = evaluate_agent(factory, [101], seed_set="custom", max_steps=500)
        self.assertEqual(len(res.turns), 2)
        self.assertEqual(res.turns[0].reasoning_content, "Hit max_tokens while thinking")
        self.assertEqual(res.turns[0].finish_reason, "length")
        self.assertTrue(res.turns[0].initial_truncated)
        self.assertFalse(res.turns[0].initial_client_error)
        self.assertFalse(res.turns[0].fence_recovered)
        assert res.turns[0].token_usage is not None
        self.assertEqual(res.turns[0].token_usage.reasoning_tokens, 110)

        self.assertEqual(res.turns[1].reasoning_content, "Fenced reasoning trace")
        self.assertTrue(res.turns[1].fence_recovered)
        self.assertEqual(res.turns[1].retry_count, 0)

        assert res.summary.llm_telemetry is not None
        self.assertEqual(res.summary.llm_telemetry.truncated_count, 1)
        self.assertEqual(res.summary.llm_telemetry.json_parse_error_count, 1)
        self.assertEqual(res.summary.llm_telemetry.fence_recovered_count, 1)
        self.assertEqual(res.summary.llm_telemetry.client_error_count, 0)
        self.assertEqual(res.summary.llm_telemetry.total_reasoning_tokens, 115)
        self.assertAlmostEqual(res.summary.truncated_rate or 0.0, 0.5)
        self.assertAlmostEqual(
            (res.summary.json_parse_error_rate or 0.0)
            + (res.summary.schema_error_rate or 0.0)
            + (res.summary.illegal_action_id_rate or 0.0)
            + (res.summary.truncated_rate or 0.0),
            res.summary.pre_masking_illegal_rate or 0.0,
        )
        self.assertEqual(res.games[0].fence_recovered_count, 1)

        # Reconstructing EvalSummary solely from GameEvalRecord preserves truncated_rate
        # and fence_recovered_count.
        game_only_summary = summarize_eval_results(res.games)
        assert game_only_summary.llm_telemetry is not None
        self.assertAlmostEqual(game_only_summary.truncated_rate or 0.0, 0.5)
        self.assertEqual(game_only_summary.llm_telemetry.truncated_count, 1)
        self.assertEqual(game_only_summary.llm_telemetry.fence_recovered_count, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_eval_artifacts([res], tmpdir)
            summary_json = json.loads(paths["summary"].read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary_json["agents"][0]["truncated_rate"], 0.5)
            telemetry = summary_json["agents"][0]["llm_telemetry"]
            self.assertEqual(telemetry["truncated_count"], 1)
            self.assertEqual(telemetry["fence_recovered_count"], 1)
            self.assertEqual(telemetry["total_reasoning_tokens"], 115)
            turn_rows = [
                json.loads(line)
                for line in paths["turns"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(turn_rows[0]["reasoning_content"], "Hit max_tokens while thinking")
            self.assertTrue(turn_rows[0]["initial_truncated"])
            self.assertEqual(turn_rows[0]["token_usage"]["reasoning_tokens"], 110)
            self.assertTrue(turn_rows[1]["fence_recovered"])

    def test_stall_invariant_and_exception_tracking(self) -> None:
        # Stall with tight max_steps.
        stalled_res = evaluate_agent(
            lambda s: HeuristicAgent(name="heuristic"),
            [101],
            max_steps=3,
        )
        self.assertEqual(stalled_res.summary.stalled_games, 1)
        self.assertEqual(stalled_res.summary.wins, 0)
        self.assertEqual(stalled_res.summary.losses, 0)
        self.assertEqual(len(stalled_res.summary.failure_details), 1)

        # Exception inside agent.select_action.
        class _BoomAgent:
            name = "boom"

            def select_action(self, state: object, legal_actions: object) -> str:
                raise RuntimeError("intentional failure")

        exc_res = evaluate_agent(lambda s: _BoomAgent(), [101], max_steps=100)
        self.assertEqual(exc_res.summary.exceptions, 1)
        self.assertEqual(exc_res.summary.invariant_violations, 0)
        assert exc_res.games[0].error is not None
        self.assertIn("intentional failure", exc_res.games[0].error)

        # Invariant violation caught and counted separately from exceptions.
        with patch(
            "astro_knights_agent.eval_harness.check_state_invariants",
            side_effect=AssertionError("mock invariant breach"),
        ):
            inv_res = evaluate_agent(
                lambda s: HeuristicAgent(name="heuristic"),
                [101],
                max_steps=100,
                verify_invariants=True,
            )
        self.assertEqual(inv_res.summary.invariant_violations, 1)
        self.assertEqual(inv_res.summary.exceptions, 0)
        self.assertEqual(inv_res.summary.stalled_games, 0)
        self.assertEqual(len(inv_res.summary.failure_details), 1)

    def test_agent_decisions_matches_turns_when_step_raises(self) -> None:
        class _IllegalActionAgent:
            name = "illegal"

            def select_action(self, state: object, legal_actions: object) -> str:
                return "not-a-real-action-id"

        res = evaluate_agent(lambda s: _IllegalActionAgent(), [101], max_steps=100)
        self.assertEqual(res.summary.exceptions, 1)
        self.assertEqual(res.games[0].agent_decisions, 1)
        self.assertEqual(len(res.turns), 1)
        self.assertEqual(res.summary.decision_latency_ms.count, 1)


class TestRunEvalCLI(unittest.TestCase):
    def test_cli_runs_baselines_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = run_eval.main(
                    [
                        "--agent",
                        "random,heuristic",
                        "--seeds",
                        "101,102",
                        "--max-steps",
                        "1000",
                        "--output-dir",
                        tmpdir,
                    ]
                )
            self.assertEqual(code, 0)
            output = stdout.getvalue()
            self.assertIn("Engine: astro-knights-engine", output)
            self.assertIn("Seed set: custom (v1, 2 seeds)", output)
            self.assertIn("random", output)
            self.assertIn("heuristic", output)
            self.assertTrue((Path(tmpdir) / "summary.json").exists())
            self.assertTrue((Path(tmpdir) / "games.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "turns.jsonl").exists())

    def test_cli_rejects_invalid_args(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = run_eval.main(["--agent", "unknown-bot"])
        self.assertEqual(code, 2)
        self.assertIn("Unknown agent", stderr.getvalue())

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = run_eval.main(["--seeds", "abc"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid integer seed", stderr.getvalue())

        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stderr(io.StringIO()):
                run_eval.main(["--seed-set", "dev", "--seeds", "1,2"])
        self.assertEqual(ctx.exception.code, 2)

        for bad_args in (
            ["--agent", "heuristic", "--max-steps", "-1"],
            ["--agent", "heuristic", "--max-retries", "-1"],
            ["--agent", "heuristic", "--max-discard-cards", "0"],
            ["--agent", "llm", "--model", "m", "--extra-body", "not-json"],
            ["--agent", "llm", "--model", "m", "--extra-body", "[1,2]"],
            ["--agent", "llm", "--model", "m", "--extra-body", '{"top_p": NaN}'],
            ["--agent", "llm", "--model", "m", "--extra-body", '{"stream": true}'],
            ["--agent", "llm", "--model", "m", "--extra-body", '{"messages": []}'],
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = run_eval.main(bad_args)
            self.assertEqual(code, 2, f"Expected exit code 2 for {bad_args}")

        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stderr(io.StringIO()):
                run_eval.main(["--agent", "llm", "--temperature", "0.5", "--omit-temperature"])
        self.assertEqual(ctx.exception.code, 2)

        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stderr(io.StringIO()):
                run_eval.main(["--agent", "llm", "--response-format", "xml"])
        self.assertEqual(ctx.exception.code, 2)

    def test_cli_records_resolved_llm_env_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(
                "os.environ",
                {
                    "ASTRO_KNIGHTS_LLM_API_KEY": "k",
                    "ASTRO_KNIGHTS_LLM_MODEL": "env-thinker",
                    "ASTRO_KNIGHTS_LLM_TEMPERATURE": "none",
                    "ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT": "none",
                    "ASTRO_KNIGHTS_LLM_EXTRA_BODY": '{"reasoning_effort": "high"}',
                },
                clear=True,
            ):
                with patch(
                    "astro_knights_agent.eval_harness.OpenAICompatibleLLMClient.generate",
                    return_value=LLMResponse(
                        raw_text='{"action_id": 1, "reasoning": "ok"}',
                        latency_ms=1.0,
                    ),
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = run_eval.main(
                            [
                                "--agent",
                                "llm",
                                "--seeds",
                                "101",
                                "--max-steps",
                                "2",
                                "--output-dir",
                                tmpdir,
                            ]
                        )
            self.assertEqual(code, 0)
            summary = json.loads((Path(tmpdir) / "summary.json").read_text(encoding="utf-8"))
            meta = summary["agents"][0]["metadata"]
            self.assertTrue(meta["omit_temperature"])
            self.assertEqual(meta["response_format"], "none")
            self.assertEqual(meta["extra_body"], {"reasoning_effort": "high"})

        # Default LLM run logs effective response_format="json_schema" rather than null.
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(
                "os.environ",
                {"ASTRO_KNIGHTS_LLM_API_KEY": "k", "ASTRO_KNIGHTS_LLM_MODEL": "default-m"},
                clear=True,
            ):
                with patch(
                    "astro_knights_agent.eval_harness.OpenAICompatibleLLMClient.generate",
                    return_value=LLMResponse(
                        raw_text='{"action_id": 1, "reasoning": "ok"}',
                        latency_ms=1.0,
                    ),
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = run_eval.main(
                            [
                                "--agent",
                                "llm",
                                "--seeds",
                                "101",
                                "--max-steps",
                                "2",
                                "--output-dir",
                                tmpdir,
                            ]
                        )
            self.assertEqual(code, 0)
            summary = json.loads((Path(tmpdir) / "summary.json").read_text(encoding="utf-8"))
            meta = summary["agents"][0]["metadata"]
            self.assertFalse(meta["omit_temperature"])
            self.assertEqual(meta["response_format"], "json_schema")
            self.assertIsNone(meta["extra_body"])

    def test_build_agent_factory_reasoning_payload_options(self) -> None:
        mock_client = MockLLMClient([])
        with self.assertRaises(ValueError):
            build_agent_factory(
                "llm",
                model="m",
                temperature=0.5,
                omit_temperature=True,
                allow_empty_api_key=True,
            )
        with patch("astro_knights_agent.eval_harness.OpenAICompatibleLLMClient") as cls_mock:
            cls_mock.return_value = mock_client
            build_agent_factory(
                "llm",
                model="o3-mini",
                api_key="k",
                omit_temperature=True,
                response_format="none",
                extra_body={"reasoning_effort": "medium"},
            )
            _, kwargs = cls_mock.call_args
            self.assertIsNone(kwargs["temperature"])
            self.assertEqual(kwargs["response_format"], "none")
            self.assertEqual(kwargs["extra_body"], {"reasoning_effort": "medium"})

    def test_eager_validation_in_build_agent_factory_and_llm_agent(self) -> None:
        mock_client = MockLLMClient([])
        with self.assertRaises(ValueError):
            build_agent_factory("llm", model="m", client=mock_client, max_retries=-1)
        with self.assertRaises(ValueError):
            build_agent_factory("llm", model="m", client=mock_client, max_discard_cards=0)
        with self.assertRaises(ValueError):
            build_agent_factory("llm", model="m", client=mock_client, few_shot_mode="invalid")
        with self.assertRaises(ValueError):
            LLMAgent(mock_client, max_discard_cards=0)

    def test_cli_few_shot_and_system_prompt_file_wiring_and_metadata(self) -> None:
        few_shot_path = Path(__file__).resolve().parent.parent / "data" / "few_shot_v1.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_path = Path(tmpdir) / "custom_sys.txt"
            sp_path.write_text("Custom tactical system prompt.", encoding="utf-8")
            out_dir = Path(tmpdir) / "out"
            captured_calls: list[dict] = []

            def _fake_generate(self, prompt, *, response_schema, system_prompt=None, schema_name="astro_knights_decision", few_shot_messages=None):
                captured_calls.append(
                    {
                        "system_prompt": system_prompt,
                        "few_shot_count": len(few_shot_messages) // 2 if few_shot_messages else 0,
                    }
                )
                return LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "ok"}',
                    latency_ms=1.0,
                )

            with patch.dict(
                "os.environ",
                {"ASTRO_KNIGHTS_LLM_API_KEY": "k", "ASTRO_KNIGHTS_LLM_MODEL": "test-fs"},
                clear=True,
            ):
                with patch(
                    "astro_knights_agent.eval_harness.OpenAICompatibleLLMClient.generate",
                    new=_fake_generate,
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = run_eval.main(
                            [
                                "--agent",
                                "llm",
                                "--seeds",
                                "101",
                                "--max-steps",
                                "10",
                                "--few-shot",
                                str(few_shot_path),
                                "--few-shot-mode",
                                "phase",
                                "--system-prompt-file",
                                str(sp_path),
                                "--output-dir",
                                str(out_dir),
                            ]
                        )
            self.assertEqual(code, 0)
            self.assertTrue(captured_calls)
            self.assertEqual(captured_calls[0]["system_prompt"], "Custom tactical system prompt.")
            self.assertEqual(captured_calls[0]["few_shot_count"], 6)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            meta = summary["agents"][0]["metadata"]
            self.assertEqual(meta["few_shot_id"], "astro-knights-step-3-1-tactical")
            self.assertEqual(meta["few_shot_version"], "v1")
            self.assertEqual(meta["few_shot_count"], 10)
            self.assertEqual(meta["few_shot_mode"], "phase")
            self.assertEqual(meta["few_shot_path"], str(few_shot_path))
            self.assertTrue(meta["system_prompt_id"].startswith("custom_sys.txt:"))
            self.assertEqual(meta["system_prompt_file"], str(sp_path))

            # Missing/empty system prompt file, missing few-shot file, or
            # --few-shot-mode without --few-shot exits with code 2.
            empty_sp = Path(tmpdir) / "empty.txt"
            empty_sp.write_text("   \n", encoding="utf-8")
            for bad_args in (
                ["--agent", "llm", "--model", "m", "--allow-empty-api-key", "--few-shot", str(Path(tmpdir) / "nope.json")],
                ["--agent", "llm", "--model", "m", "--allow-empty-api-key", "--few-shot-mode", "phase"],
                ["--agent", "llm", "--model", "m", "--allow-empty-api-key", "--few-shot-mode", "static"],
                ["--agent", "llm", "--model", "m", "--allow-empty-api-key", "--system-prompt-file", str(Path(tmpdir) / "nope.txt")],
                ["--agent", "llm", "--model", "m", "--allow-empty-api-key", "--system-prompt-file", str(empty_sp)],
            ):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    bad_code = run_eval.main(bad_args)
                self.assertEqual(bad_code, 2, f"Expected exit code 2 for {bad_args}")

            # Omitting --few-shot-mode with --few-shot defaults to "static".
            default_out = Path(tmpdir) / "out_default_mode"
            with patch.dict(
                "os.environ",
                {"ASTRO_KNIGHTS_LLM_API_KEY": "k", "ASTRO_KNIGHTS_LLM_MODEL": "test-fs"},
                clear=True,
            ):
                with patch(
                    "astro_knights_agent.eval_harness.OpenAICompatibleLLMClient.generate",
                    new=_fake_generate,
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        default_code = run_eval.main(
                            [
                                "--agent",
                                "llm",
                                "--seeds",
                                "101",
                                "--max-steps",
                                "10",
                                "--few-shot",
                                str(few_shot_path),
                                "--output-dir",
                                str(default_out),
                            ]
                        )
            self.assertEqual(default_code, 0)
            default_summary = json.loads(
                (default_out / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                default_summary["agents"][0]["metadata"]["few_shot_mode"],
                "static",
            )

    def test_format_engine_header_distinguishes_installed_pinned_and_editable(self) -> None:
        pinned = "ee8056a353e900d634eeac2bdab1332f11817052b74245f0bd2bda97602ab6e2"
        other = "1111111111112222222222223333333333334444"
        self.assertEqual(
            run_eval._format_engine_header(
                {"version": "0.1.0", "installed_commit": pinned, "pinned_ref": pinned, "editable": False}
            ),
            "Engine: astro-knights-engine 0.1.0 (commit ee8056a353e9)",
        )
        self.assertEqual(
            run_eval._format_engine_header(
                {"version": "0.1.0", "installed_commit": other, "pinned_ref": pinned, "editable": False}
            ),
            "Engine: astro-knights-engine 0.1.0 (commit 111111111111, pinned ee8056a353e9)",
        )
        self.assertEqual(
            run_eval._format_engine_header(
                {"version": "0.1.0", "installed_commit": None, "pinned_ref": pinned, "editable": True}
            ),
            "Engine: astro-knights-engine 0.1.0 (editable, pinned ee8056a353e9)",
        )
        self.assertEqual(
            run_eval._format_engine_header(
                {"version": "0.1.0", "installed_commit": other, "pinned_ref": pinned, "editable": True}
            ),
            "Engine: astro-knights-engine 0.1.0 (commit 111111111111, pinned ee8056a353e9, editable)",
        )
        self.assertEqual(
            run_eval._format_engine_header(
                {"version": "0.1.0", "installed_commit": None, "pinned_ref": None, "editable": False}
            ),
            "Engine: astro-knights-engine 0.1.0 (unpinned)",
        )


class TestEnginePinningMetadata(unittest.TestCase):
    def test_pyproject_pins_engine_to_commit_sha(self) -> None:
        pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        text = pyproject_path.read_text(encoding="utf-8")
        match = re.search(
            r"astro-knights-engine\s*@\s*git\+https://github\.com/prhineh1/Astro-Knights-Engine\.git@([0-9a-fA-F]+)",
            text,
        )
        self.assertIsNotNone(match, "Expected astro-knights-engine to be pinned to a commit SHA")
        assert match is not None
        self.assertIn(len(match.group(1)), (40, 64))
        self.assertNotIn("@main", text)

    def test_get_engine_info_reads_git_direct_url_and_requires(self) -> None:
        sha = "ee8056a353e900d634eeac2bdab1332f11817052b74245f0bd2bda97602ab6e2"
        engine_dist = MagicMock()
        engine_dist.version = "0.1.0"
        engine_dist.read_text.return_value = json.dumps(
            {
                "url": "https://github.com/prhineh1/Astro-Knights-Engine.git",
                "vcs_info": {"vcs": "git", "commit_id": sha, "requested_revision": sha},
            }
        )
        agent_dist = MagicMock()
        agent_dist.requires = [
            f"astro-knights-engine @ git+https://github.com/prhineh1/Astro-Knights-Engine.git@{sha}"
        ]

        def _fake_dist(name: str) -> MagicMock:
            return engine_dist if name == "astro-knights-engine" else agent_dist

        with patch("astro_knights_agent.eval_harness.importlib.metadata.distribution", side_effect=_fake_dist):
            info = get_engine_info()

        self.assertEqual(info["package"], "astro-knights-engine")
        self.assertEqual(info["version"], "0.1.0")
        self.assertEqual(info["pinned_ref"], sha)
        self.assertEqual(info["installed_commit"], sha)
        self.assertFalse(info["editable"])

    def test_parse_pinned_ref_matches_exact_pep503_name(self) -> None:
        sha = "ee8056a353e900d634eeac2bdab1332f11817052b74245f0bd2bda97602ab6e2"
        other_sha = "1111111111112222222222223333333333334444"
        url, ref = _parse_pinned_ref_from_requires(
            [
                f"astro-knights-engine-extra @ git+https://github.com/example/extra.git@{other_sha}",
                f"astro_knights_engine @ git+https://github.com/prhineh1/Astro-Knights-Engine.git@{sha}",
            ]
        )
        self.assertEqual(ref, sha)
        self.assertEqual(url, f"git+https://github.com/prhineh1/Astro-Knights-Engine.git@{sha}")

        self.assertEqual(
            _parse_pinned_ref_from_requires(
                [f"astro-knights-engine-extra @ git+https://github.com/example/extra.git@{other_sha}"]
            ),
            (None, None),
        )


if __name__ == "__main__":
    unittest.main()
