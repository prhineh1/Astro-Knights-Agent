"""Unit tests for deterministic trajectory replay, diagnostics, tagging, and CLI."""

from __future__ import annotations

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

from astro_knights_engine import (
    Action,
    CardType,
    GameOutcome,
    HeuristicAgent,
    RandomAgent,
    TurnPhase,
    build_initial_mvp_state,
    get_legal_actions,
)

from astro_knights_agent import (
    CANONICAL_FAILURE_TAGS,
    EngineAdapter,
    EvalRunResult,
    ReplayMismatchError,
    ReplayResult,
    ReplayStep,
    TurnProgressionPoint,
    aggregate_diagnostics,
    compare_against_reference,
    compute_game_diagnostics,
    create_tag_template,
    evaluate_agent,
    format_diagnostics_report,
    format_replay_step,
    load_eval_run,
    load_tag_file,
    prune_legal_actions,
    replay_game,
    summarize_tags,
    validate_tag_data,
    write_eval_artifacts,
    write_tag_file,
)
from scripts import analyze_run


def _write_run(
    root: Path,
    results: list[EvalRunResult],
) -> Path:
    write_eval_artifacts(results, root)
    return root


def _make_fake_step(
    *,
    state,
    step_index: int,
    chosen_action_id: str,
    legal_actions: list[Action] | None = None,
    reasoning: str | None = None,
    reasoning_content: str | None = None,
) -> ReplayStep:
    legal = tuple(get_legal_actions(state) if legal_actions is None else legal_actions)
    pruned = prune_legal_actions(state, legal)
    chosen_label = next(
        (a.label for a in legal if a.action_id == chosen_action_id),
        chosen_action_id,
    )
    return ReplayStep(
        seed=101,
        agent_name="test-agent",
        step_index=step_index,
        turn=state.turn_number,
        phase=state.phase.value,
        pending_kind=(
            state.pending_resolution.kind
            if state.pending_resolution is not None
            else None
        ),
        state=state,
        legal_actions=legal,
        pruned=pruned,
        chosen_action_id=chosen_action_id,
        chosen_action_label=chosen_label,
        chosen_action_number=pruned.action_id_to_number.get(chosen_action_id),
        reasoning=reasoning,
        reasoning_content=reasoning_content,
        finish_reason="stop",
        used_fallback=False,
        retry_count=0,
        pre_masking_legal=True,
        trace={},
    )


class TestDeterministicReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.random_res = evaluate_agent(
            lambda seed: RandomAgent(seed=seed, name="random"),
            [101, 102],
            seed_set="custom",
            agent_name="random",
            verify_invariants=False,
        )
        cls.heuristic_res = evaluate_agent(
            lambda seed: HeuristicAgent(name="heuristic"),
            [101],
            seed_set="custom",
            agent_name="heuristic",
            verify_invariants=False,
        )

    def test_replay_matches_eval_artifacts_with_zero_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(
                Path(tmp) / "run",
                [self.random_res, self.heuristic_res],
            )
            loaded = load_eval_run(run_dir)
            self.assertIsNotNone(loaded.summary)
            self.assertEqual(len(loaded.games), 3)

            for game in loaded.games:
                turns = loaded.turns_for(game)
                replay = replay_game(game, turns)
                self.assertEqual(replay.outcome, game["outcome"])
                self.assertEqual(replay.won, game["won"])
                self.assertEqual(replay.turns, game["turns"])
                self.assertEqual(replay.forced_actions, game["forced_actions"])
                self.assertEqual(replay.agent_decisions, game["agent_decisions"])
                self.assertEqual(len(replay.steps), game["agent_decisions"])
                self.assertTrue(replay.turn_progression)

            # Every forced end_main_phase should be captured accurately.
            h_game = loaded.filter_games(agent="heuristic", seeds=[101])[0]
            h_replay = replay_game(h_game, loaded.turns_for(h_game))
            h_diag = compute_game_diagnostics(h_replay)
            self.assertGreaterEqual(h_diag.main_phases_ended, h_replay.forced_main_phases_ended)
            self.assertGreater(h_diag.main_phases_ended, 0)

    def test_format_replay_step_includes_board_actions_and_reasoning(self) -> None:
        base = build_initial_mvp_state(rng_seed=101)
        adapter = EngineAdapter()
        adv = adapter.advance(base)
        chosen = adv.legal_actions[0]
        step = _make_fake_step(
            state=adv.state,
            step_index=0,
            chosen_action_id=chosen.action_id,
            legal_actions=list(adv.legal_actions),
            reasoning="Test reasoning text.",
            reasoning_content="Internal thinking trace.",
        )
        rendered = format_replay_step(step)
        self.assertIn("Hand (", rendered)
        self.assertIn("Equipped Weapons (", rendered)
        self.assertIn("Play Area (", rendered)
        self.assertIn("Player Discard (bottom->top", rendered)
        self.assertIn("Market Row (", rendered)
        self.assertIn("Legal Actions (choose 1..", rendered)
        self.assertIn(f"Chosen: #1 {chosen.label} ({chosen.action_id})", rendered)
        self.assertIn("Reasoning: Test reasoning text.", rendered)
        self.assertIn("Reasoning Content: Internal thinking trace.", rendered)

    def test_replay_resolves_pruned_equivalent_action_number(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        replay = replay_game(game, turns)
        for step in replay.steps:
            self.assertIsNotNone(step.chosen_action_number)
            self.assertGreaterEqual(step.chosen_action_number, 1)
            self.assertLessEqual(step.chosen_action_number, len(step.pruned.kept))

    def test_replay_raises_on_turn_mismatch(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[0]["turn"] = 999
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Turn mismatch", str(ctx.exception))

    def test_replay_raises_on_phase_mismatch(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[0]["phase"] = "player_attack"
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Phase mismatch", str(ctx.exception))

    def test_replay_raises_on_pending_kind_mismatch(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[0]["pending_kind"] = "unexpected_pending"
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Pending resolution mismatch", str(ctx.exception))

    def test_replay_raises_on_legal_count_and_illegal_action(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[0]["legal_action_count"] = 999
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Legal action count mismatch", str(ctx.exception))

        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[0]["chosen_action_id"] = "nonexistent_action"
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Illegal logged action", str(ctx.exception))

    def test_replay_raises_on_non_contiguous_step_index(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        turns[1]["step_index"] = 5
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("Non-contiguous step_index", str(ctx.exception))

    def test_replay_raises_on_truncated_trace(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ][:-1]
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, turns)
        self.assertIn("ended early", str(ctx.exception))

    def test_replay_raises_on_extra_step_and_outcome_mismatch(self) -> None:
        game = self.random_res.games[0].to_dict()
        turns = [
            t.to_dict()
            for t in self.random_res.turns
            if t.seed == game["seed"]
        ]
        extra = dict(turns[-1])
        extra["step_index"] = len(turns)
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(game, [*turns, extra])
        self.assertIn("extra step", str(ctx.exception))

        bad_game = dict(game)
        bad_game["outcome"] = GameOutcome.VICTORY.value
        with self.assertRaises(ReplayMismatchError) as ctx:
            replay_game(bad_game, turns)
        self.assertIn("Outcome mismatch", str(ctx.exception))


class TestDiagnosticsAndAggregation(unittest.TestCase):
    def test_diagnostic_metrics_on_controlled_steps(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        player = base.players[0]
        hw = base.homeworld

        # Step 0: Early weapon purchase (buy_supply:weapon_56)
        buy_weapon_state = replace(
            base,
            turn_number=3,
            phase=TurnPhase.PLAYER_MAIN,
            players=(replace(player, energy=6),),
        )
        buy_weapon_step = _make_fake_step(
            state=buy_weapon_state,
            step_index=0,
            chosen_action_id="buy_supply:weapon_56",
            legal_actions=[
                Action(action_id="buy_supply:weapon_56", kind="buy_supply", label="Gain weapon"),
                Action(action_id="end_main_phase", kind="end_main_phase", label="End Main Phase"),
            ],
        )

        # Step 1: Silas & Ylong both at Full Power, Silas injured & active, weapon equipped, skipped!
        equipped_weapon = next(c for c in player.hand if c.card_type == CardType.WEAPON)
        hand_without_weapon = tuple(
            c for c in player.hand if c.instance_id != equipped_weapon.instance_id
        )
        full_power_player = replace(
            player,
            power=player.max_power,
            health=player.max_health - 3,
            energy=4,
            is_exhausted=False,
            hand=hand_without_weapon,
            equipped_weapons=(equipped_weapon,),
        )
        full_power_hw = replace(hw, power=hw.max_power)
        skip_state = replace(
            base,
            turn_number=5,
            phase=TurnPhase.PLAYER_MAIN,
            players=(full_power_player,),
            homeworld=full_power_hw,
        )
        skip_step = _make_fake_step(
            state=skip_state,
            step_index=1,
            chosen_action_id="end_main_phase",
            legal_actions=[
                Action(action_id="activate_hero_ability", kind="activate_hero_ability", label="Silas heal"),
                Action(action_id="activate_homeworld_ability", kind="activate_homeworld_ability", label="Ylong +3"),
                Action(action_id="end_main_phase", kind="end_main_phase", label="End Main Phase"),
            ],
        )

        # Step 2: End attack phase with unfired equipped weapon
        attack_state = replace(
            base,
            turn_number=6,
            phase=TurnPhase.PLAYER_ATTACK,
            players=(
                replace(
                    player,
                    hand=hand_without_weapon,
                    equipped_weapons=(equipped_weapon,),
                ),
            ),
        )
        attack_step = _make_fake_step(
            state=attack_state,
            step_index=2,
            chosen_action_id="end_attack_phase",
            legal_actions=[
                Action(
                    action_id=f"attack_weapon:{equipped_weapon.instance_id}",
                    kind="attack_weapon",
                    label="Attack with Blaster",
                ),
                Action(action_id="end_attack_phase", kind="end_attack_phase", label="End Attack Phase"),
            ],
        )

        # Step 3: Draw-phase discard placing starter Power Core before a higher-cost supply card
        starter_card = next(c for c in player.hand if c.card_id == "power_core")
        hand_without_starter = tuple(
            c for c in player.hand if c.instance_id != starter_card.instance_id
        )
        weapon_deck = next(
            d for d in base.market_row.supply_decks if d.deck_id.value == "weapon_56"
        )
        upgraded_card = weapon_deck.cards[0]
        updated_decks = tuple(
            replace(d, cards=d.cards[1:]) if d.deck_id.value == "weapon_56" else d
            for d in base.market_row.supply_decks
        )
        draw_state = replace(
            base,
            turn_number=7,
            phase=TurnPhase.PLAYER_DRAW,
            market_row=replace(base.market_row, supply_decks=updated_decks),
            players=(
                replace(
                    player,
                    hand=hand_without_starter,
                    play_area=(starter_card, upgraded_card),
                ),
            ),
        )
        draw_step = _make_fake_step(
            state=draw_state,
            step_index=3,
            chosen_action_id=f"discard_played:{starter_card.instance_id}",
            legal_actions=[
                Action(
                    action_id=f"discard_played:{starter_card.instance_id}",
                    kind="discard_played",
                    label="Discard Power Core",
                ),
                Action(
                    action_id=f"discard_played:{upgraded_card.instance_id}",
                    kind="discard_played",
                    label="Discard Particle Cannon",
                ),
            ],
        )

        final_state = replace(
            base,
            turn_number=10,
            phase=TurnPhase.GAME_OVER,
            outcome=GameOutcome.DEFEAT_HOMEWORLD,
            active_player_id=None,
            boss=replace(base.boss, health=32),
            homeworld=replace(hw, health=0),
        )
        replay = ReplayResult(
            seed=101,
            agent_name="test-agent",
            outcome=GameOutcome.DEFEAT_HOMEWORLD.value,
            won=False,
            turns=10,
            forced_actions=4,
            agent_decisions=4,
            initial_state=base,
            final_state=final_state,
            steps=(buy_weapon_step, skip_step, attack_step, draw_step),
            silas_exhausted_turn=8,
            turn_progression=(
                TurnProgressionPoint(1, 50, 1, 0, 0, 30, 10, False),
                TurnProgressionPoint(6, 40, 2, 4, 4, 15, 6, False),
                TurnProgressionPoint(10, 32, 2, 5, 5, 0, 0, True),
            ),
            forced_main_phases_ended=1,
            forced_wasted_energy=2,
            forced_max_wasted_energy=2,
        )

        diag = compute_game_diagnostics(replay, early_turn_cutoff=8)
        self.assertEqual(diag.early_weapon_acquisitions, 1)
        self.assertEqual(diag.early_fuel_acquisitions, 0)
        self.assertEqual(diag.purchases_by_deck, {"weapon_56": 1})
        self.assertEqual(diag.main_phases_ended, 2)  # 1 voluntary + 1 forced
        self.assertEqual(diag.total_wasted_energy, 6)  # 4 voluntary + 2 forced
        self.assertEqual(diag.max_wasted_energy, 4)
        self.assertEqual(diag.silas_full_power_decisions_skipped, 1)
        self.assertEqual(diag.ylong_full_power_decisions_skipped, 1)
        self.assertEqual(diag.silas_exhausted_turn, 8)
        self.assertEqual(diag.end_attack_with_unfired_weapons_count, 1)
        self.assertEqual(diag.unfired_weapons_left_total, 1)
        self.assertEqual(diag.draw_discard_decisions, 1)
        self.assertEqual(diag.draw_discard_nontrivial_choices, 1)
        self.assertEqual(diag.draw_discard_lower_cost_before_higher_count, 1)
        self.assertEqual(diag.draw_discard_starter_before_upgraded_count, 1)
        self.assertEqual(diag.boss_damage_dealt, 18)
        self.assertEqual(diag.max_droid_count, 5)
        self.assertEqual(diag.turn_reached_4_droids, 6)
        self.assertIn("missed_combo_charge_timing", diag.suggested_tags)

        agg = aggregate_diagnostics([diag])
        self.assertEqual(agg.num_games, 1)
        self.assertEqual(agg.total_wasted_energy, 6)
        self.assertEqual(agg.total_main_phases_ended, 2)
        self.assertAlmostEqual(agg.avg_wasted_energy_per_main_phase, 3.0)
        self.assertEqual(agg.silas_exhausted_games, 1)
        self.assertAlmostEqual(agg.avg_silas_exhausted_turn, 8.0)

        empty_agg = aggregate_diagnostics([])
        self.assertEqual(empty_agg.num_games, 0)

    def test_no_false_positive_ability_skips_when_activated_later_in_main_phase(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        player = base.players[0]
        hw = base.homeworld
        weapon = next(c for c in player.hand if c.card_type == CardType.WEAPON)
        fuel = next(c for c in player.hand if c.card_type == CardType.FUEL)
        hand_rest = tuple(
            c
            for c in player.hand
            if c.instance_id not in {weapon.instance_id, fuel.instance_id}
        )
        full_power_state = replace(
            base,
            turn_number=5,
            phase=TurnPhase.PLAYER_MAIN,
            players=(
                replace(
                    player,
                    power=player.max_power,
                    health=player.max_health - 2,
                    is_exhausted=False,
                    hand=(fuel, *hand_rest),
                    equipped_weapons=(weapon,),
                ),
            ),
            homeworld=replace(hw, power=hw.max_power),
        )
        main_legal = [
            Action(action_id=f"play_card:{fuel.instance_id}", kind="play_card", label="Play Power Core"),
            Action(action_id="activate_hero_ability", kind="activate_hero_ability", label="Silas heal"),
            Action(action_id="activate_homeworld_ability", kind="activate_homeworld_ability", label="Ylong +3"),
            Action(action_id="end_main_phase", kind="end_main_phase", label="End Main Phase"),
        ]
        play_fuel_step = _make_fake_step(
            state=full_power_state,
            step_index=0,
            chosen_action_id=f"play_card:{fuel.instance_id}",
            legal_actions=main_legal,
        )
        activate_silas_step = _make_fake_step(
            state=full_power_state,
            step_index=1,
            chosen_action_id="activate_hero_ability",
            legal_actions=main_legal[1:],
        )
        activate_ylong_step = _make_fake_step(
            state=replace(
                full_power_state,
                players=(replace(full_power_state.players[0], power=0),),
            ),
            step_index=2,
            chosen_action_id="activate_homeworld_ability",
            legal_actions=main_legal[2:],
        )
        end_main_step = _make_fake_step(
            state=replace(
                full_power_state,
                players=(replace(full_power_state.players[0], power=0),),
                homeworld=replace(hw, power=0),
            ),
            step_index=3,
            chosen_action_id="end_main_phase",
            legal_actions=[main_legal[3]],
        )
        replay = ReplayResult(
            seed=101,
            agent_name="test-agent",
            outcome=GameOutcome.VICTORY.value,
            won=True,
            turns=5,
            forced_actions=0,
            agent_decisions=4,
            initial_state=base,
            final_state=base,
            steps=(play_fuel_step, activate_silas_step, activate_ylong_step, end_main_step),
            silas_exhausted_turn=None,
            turn_progression=(),
        )
        diag = compute_game_diagnostics(replay)
        self.assertEqual(diag.silas_full_power_decisions_skipped, 0)
        self.assertEqual(diag.ylong_full_power_decisions_skipped, 0)
        self.assertEqual(diag.silas_ability_activations, 1)
        self.assertEqual(diag.ylong_ability_activations, 1)

    def test_discard_hand_ordering_excludes_end_draw_and_kept_cards(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        player = base.players[0]
        starter = next(c for c in player.hand if c.card_id == "power_core")
        starter_2 = next(
            c
            for c in player.hand
            if c.card_id == "power_core" and c.instance_id != starter.instance_id
        )
        weapon_deck = next(
            d for d in base.market_row.supply_decks if d.deck_id.value == "weapon_56"
        )
        upgraded = weapon_deck.cards[0]
        updated_decks = tuple(
            replace(d, cards=d.cards[1:]) if d.deck_id.value == "weapon_56" else d
            for d in base.market_row.supply_decks
        )
        base_with_upgraded = replace(
            base,
            market_row=replace(base.market_row, supply_decks=updated_decks),
        )

        # Case 1: Only identical starters in hand + end_draw_phase -> NOT nontrivial
        draw_identical = replace(
            base,
            turn_number=4,
            phase=TurnPhase.PLAYER_DRAW,
            players=(replace(player, hand=(starter, starter_2)),),
        )
        step_identical = _make_fake_step(
            state=draw_identical,
            step_index=0,
            chosen_action_id=f"discard_hand:{starter.instance_id}",
            legal_actions=[
                Action(action_id=f"discard_hand:{starter.instance_id}", kind="discard_hand", label="Discard Power Core"),
                Action(action_id=f"discard_hand:{starter_2.instance_id}", kind="discard_hand", label="Discard Power Core"),
                Action(action_id="end_draw_phase", kind="end_draw_phase", label="End Draw Phase"),
            ],
        )

        # Case 2: Discard starter, KEEP upgraded card -> nontrivial, NOT flagged as bad ordering
        draw_keep = replace(
            base_with_upgraded,
            turn_number=5,
            phase=TurnPhase.PLAYER_DRAW,
            players=(replace(player, hand=(starter, upgraded)),),
        )
        step_keep = _make_fake_step(
            state=draw_keep,
            step_index=1,
            chosen_action_id=f"discard_hand:{starter.instance_id}",
            legal_actions=[
                Action(action_id=f"discard_hand:{starter.instance_id}", kind="discard_hand", label="Discard Power Core"),
                Action(action_id=f"discard_hand:{upgraded.instance_id}", kind="discard_hand", label="Discard Particle Cannon"),
                Action(action_id="end_draw_phase", kind="end_draw_phase", label="End Draw Phase"),
            ],
        )
        step_end_keep = _make_fake_step(
            state=replace(draw_keep, players=(replace(player, hand=(upgraded,)),)),
            step_index=2,
            chosen_action_id="end_draw_phase",
            legal_actions=[
                Action(action_id=f"discard_hand:{upgraded.instance_id}", kind="discard_hand", label="Discard Particle Cannon"),
                Action(action_id="end_draw_phase", kind="end_draw_phase", label="End Draw Phase"),
            ],
        )

        # Case 3: Discard starter AND THEN discard upgraded card in same draw phase -> flagged!
        draw_both = replace(
            base_with_upgraded,
            turn_number=6,
            phase=TurnPhase.PLAYER_DRAW,
            players=(replace(player, hand=(starter, upgraded)),),
        )
        step_both_1 = _make_fake_step(
            state=draw_both,
            step_index=3,
            chosen_action_id=f"discard_hand:{starter.instance_id}",
            legal_actions=[
                Action(action_id=f"discard_hand:{starter.instance_id}", kind="discard_hand", label="Discard Power Core"),
                Action(action_id=f"discard_hand:{upgraded.instance_id}", kind="discard_hand", label="Discard Particle Cannon"),
                Action(action_id="end_draw_phase", kind="end_draw_phase", label="End Draw Phase"),
            ],
        )
        step_both_2 = _make_fake_step(
            state=replace(draw_both, players=(replace(player, hand=(upgraded,)),)),
            step_index=4,
            chosen_action_id=f"discard_hand:{upgraded.instance_id}",
            legal_actions=[
                Action(action_id=f"discard_hand:{upgraded.instance_id}", kind="discard_hand", label="Discard Particle Cannon"),
                Action(action_id="end_draw_phase", kind="end_draw_phase", label="End Draw Phase"),
            ],
        )

        replay = ReplayResult(
            seed=101,
            agent_name="test-agent",
            outcome=GameOutcome.VICTORY.value,
            won=True,
            turns=6,
            forced_actions=0,
            agent_decisions=5,
            initial_state=base,
            final_state=base,
            steps=(step_identical, step_keep, step_end_keep, step_both_1, step_both_2),
            silas_exhausted_turn=None,
            turn_progression=(),
        )
        diag = compute_game_diagnostics(replay)
        self.assertEqual(diag.draw_discard_decisions, 4)
        self.assertEqual(diag.draw_discard_nontrivial_choices, 2)
        self.assertEqual(diag.draw_discard_lower_cost_before_higher_count, 1)
        self.assertEqual(diag.draw_discard_starter_before_upgraded_count, 1)

    def test_unfired_weapons_counts_legal_attacks_only(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        player = base.players[0]
        w1 = next(c for c in player.hand if c.card_type == CardType.WEAPON)
        weapon_deck = next(
            d for d in base.market_row.supply_decks if d.deck_id.value == "weapon_56"
        )
        w2 = weapon_deck.cards[0]
        updated_decks = tuple(
            replace(d, cards=d.cards[1:]) if d.deck_id.value == "weapon_56" else d
            for d in base.market_row.supply_decks
        )
        hand_without_w1 = tuple(c for c in player.hand if c.instance_id != w1.instance_id)
        attack_state = replace(
            base,
            turn_number=6,
            phase=TurnPhase.PLAYER_ATTACK,
            market_row=replace(base.market_row, supply_decks=updated_decks),
            players=(replace(player, hand=hand_without_w1, equipped_weapons=(w1, w2)),),
        )
        attack_step = _make_fake_step(
            state=attack_state,
            step_index=0,
            chosen_action_id="end_attack_phase",
            legal_actions=[
                Action(action_id=f"attack_weapon:{w1.instance_id}", kind="attack_weapon", label="Attack w1"),
                Action(action_id="end_attack_phase", kind="end_attack_phase", label="End Attack Phase"),
            ],
        )
        replay = ReplayResult(
            seed=101,
            agent_name="test-agent",
            outcome=GameOutcome.VICTORY.value,
            won=True,
            turns=6,
            forced_actions=0,
            agent_decisions=1,
            initial_state=base,
            final_state=base,
            steps=(attack_step,),
            silas_exhausted_turn=None,
            turn_progression=(),
        )
        diag = compute_game_diagnostics(replay)
        self.assertEqual(diag.end_attack_with_unfired_weapons_count, 1)
        self.assertEqual(diag.unfired_weapons_left_total, 1)


class TestTaggingAndComparison(unittest.TestCase):
    def test_tag_template_validation_and_summary(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        replay_a = ReplayResult(
            seed=101,
            agent_name="llm:test",
            outcome="defeat_homeworld",
            won=False,
            turns=20,
            forced_actions=0,
            agent_decisions=0,
            initial_state=base,
            final_state=base,
            steps=(),
            silas_exhausted_turn=None,
            turn_progression=(),
        )
        replay_b = replace(replay_a, seed=102)
        diags = [compute_game_diagnostics(replay_a), compute_game_diagnostics(replay_b)]
        template = create_tag_template(diags, run_dir="runs/demo")
        self.assertEqual(template["canonical_tags"], list(CANONICAL_FAILURE_TAGS))
        self.assertEqual(len(template["entries"]), 2)

        template["entries"][0]["tags"] = [
            "discard_order_blindness",
            "missed_combo_charge_timing",
        ]
        template["entries"][0]["turning_point_steps"] = [8, 15]
        template["entries"][0]["notes"] = "Placed Power Core before Particle Cannon."

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diagnosis.json"
            write_tag_file(template, path)
            loaded = load_tag_file(path)

        summary = summarize_tags(loaded)
        self.assertEqual(summary["total_entries"], 2)
        self.assertEqual(summary["tagged_entries"], 1)
        self.assertEqual(summary["untagged_entries"], 1)
        self.assertEqual(summary["turning_point_count"], 2)
        self.assertEqual(summary["tag_counts"]["discard_order_blindness"], 1)
        self.assertEqual(summary["tag_counts"]["missed_combo_charge_timing"], 1)
        self.assertAlmostEqual(summary["tag_rates_of_tagged"]["discard_order_blindness"], 1.0)
        self.assertAlmostEqual(summary["tag_rates_of_total"]["discard_order_blindness"], 0.5)

        filtered = summarize_tags(loaded, allowed_keys={("llm:test", 102)})
        self.assertEqual(filtered["total_entries"], 1)
        self.assertEqual(filtered["tagged_entries"], 0)

    def test_validate_tag_data_rejects_invalid_inputs(self) -> None:
        bad_tag = {
            "entries": [
                {"agent_name": "a", "seed": 1, "tags": ["not_a_real_tag"]}
            ]
        }
        with self.assertRaises(ValueError):
            validate_tag_data(bad_tag)

        dup = {
            "entries": [
                {"agent_name": "a", "seed": 1, "tags": []},
                {"agent_name": "a", "seed": 1, "tags": []},
            ]
        }
        with self.assertRaises(ValueError):
            validate_tag_data(dup)

        bad_step = {
            "entries": [
                {"agent_name": "a", "seed": 1, "turning_point_steps": [True]}
            ]
        }
        with self.assertRaises(ValueError):
            validate_tag_data(bad_step)

        for bad_seed in (True, False, 1.5, "101", None, []):
            with self.assertRaises(ValueError):
                validate_tag_data({"entries": [{"agent_name": "a", "seed": bad_seed}]})

        for bad_agent in ("", None, 123, []):
            with self.assertRaises(ValueError):
                validate_tag_data({"entries": [{"agent_name": bad_agent, "seed": 1}]})

    def test_compare_against_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            ref_dir.mkdir()
            (ref_dir / "games.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"seed": 101, "agent_name": "heuristic", "won": True, "outcome": "victory", "turns": 22, "final_homeworld_health": 15}),
                        json.dumps({"seed": 102, "agent_name": "heuristic", "won": False, "outcome": "defeat_homeworld", "turns": 30, "final_homeworld_health": 0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (ref_dir / "turns.jsonl").write_text("", encoding="utf-8")
            ref_run = load_eval_run(ref_dir)

            primary = [
                {"seed": 101, "agent_name": "llm:test", "won": False, "outcome": "defeat_homeworld", "turns": 28},
                {"seed": 102, "agent_name": "llm:test", "won": False, "outcome": "defeat_homeworld", "turns": 25},
            ]
            cmp = compare_against_reference(primary, ref_run)
            self.assertEqual(cmp["reference_agent"], "heuristic")
            self.assertEqual(cmp["matched_games"], 2)
            self.assertEqual(cmp["both_lost"], 1)
            self.assertEqual(len(cmp["losses_where_reference_won"]), 1)
            self.assertEqual(cmp["losses_where_reference_won"][0]["seed"], 101)

            with self.assertRaises(ValueError):
                compare_against_reference(primary, ref_run, ref_agent="missing")

    def test_format_diagnostics_report_disambiguates_multi_agent_reference_losses(self) -> None:
        base = EngineAdapter().advance(build_initial_mvp_state(rng_seed=101)).state
        replay = ReplayResult(
            seed=101,
            agent_name="a",
            outcome="defeat_homeworld",
            won=False,
            turns=10,
            forced_actions=0,
            agent_decisions=0,
            initial_state=base,
            final_state=base,
            steps=(),
            silas_exhausted_turn=None,
            turn_progression=(),
        )
        diags = [compute_game_diagnostics(replay)]
        agg = aggregate_diagnostics(diags)
        multi_cmp = {
            "reference_agent": "heuristic",
            "reference_run_dir": "runs/ref",
            "matched_games": 2,
            "both_won": 0,
            "both_lost": 0,
            "losses_where_reference_won": [
                {"seed": 101, "agent_name": "agent_a"},
                {"seed": 101, "agent_name": "agent_b"},
            ],
        }
        rendered = format_diagnostics_report(diags, agg, comparison=multi_cmp)
        self.assertIn("101 (agent_a), 101 (agent_b)", rendered)

        single_cmp = {
            **multi_cmp,
            "losses_where_reference_won": [{"seed": 101, "agent_name": "agent_a"}],
        }
        rendered_single = format_diagnostics_report(diags, agg, comparison=single_cmp)
        self.assertIn("Priority review seeds (lost while ref won): 101", rendered_single)
        self.assertNotIn("101 (agent_a)", rendered_single)


class TestAnalyzeRunCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.random_res = evaluate_agent(
            lambda seed: RandomAgent(seed=seed, name="random"),
            [101, 102],
            seed_set="custom",
            agent_name="random",
            verify_invariants=False,
        )

    def test_cli_summary_replay_tags_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run(root / "run", [self.random_res])
            tags_path = root / "diagnosis.json"
            out_json = root / "analysis.json"

            # Summary + init tags + output JSON
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_run.main(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--losses-only",
                        "--agent",
                        "random",
                        "--seeds",
                        "101,102",
                        "--tags-file",
                        str(tags_path),
                        "--init-tags",
                        "--compare-dir",
                        str(run_dir),
                        "--output-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Aggregate Diagnostic Signals:", buf.getvalue())
            self.assertIn("Reference Comparison", buf.getvalue())
            self.assertTrue(tags_path.exists())
            self.assertTrue(out_json.exists())

            analysis = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(analysis["aggregate"]["num_games"], 2)
            self.assertNotIn("turn", analysis["filters"])
            self.assertNotIn("phase", analysis["filters"])
            self.assertNotIn("replay_filters", analysis)
            self.assertIsNotNone(analysis["comparison"])
            self.assertIsNotNone(analysis["tag_summary"])

            # Refuse overwrite without --overwrite-tags
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = analyze_run.main(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--tags-file",
                        str(tags_path),
                        "--init-tags",
                    ]
                )
            self.assertEqual(rc, 2)

            # Edit tag file and summarize
            tag_data = load_tag_file(tags_path)
            tag_data["entries"][0]["tags"] = ["discard_order_blindness"]
            write_tag_file(tag_data, tags_path)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_run.main(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--tags-file",
                        str(tags_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("discard_order_blindness: 1", buf.getvalue())

            # Replay mode filtered to seed 101, turn 1, player_main
            replay_json = root / "replay_analysis.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = analyze_run.main(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--seed",
                        "101",
                        "--turn",
                        "1",
                        "--phase",
                        "player_main",
                        "--replay",
                        "--max-discard-cards",
                        "5",
                        "--output-json",
                        str(replay_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Seed 101", buf.getvalue())
            self.assertIn("Legal Actions", buf.getvalue())
            self.assertIn("Chosen:", buf.getvalue())
            replay_analysis = json.loads(replay_json.read_text(encoding="utf-8"))
            self.assertEqual(
                replay_analysis["replay_filters"],
                {"turn": 1, "phase": "player_main"},
            )
            self.assertNotIn("turn", replay_analysis["filters"])
            self.assertNotIn("phase", replay_analysis["filters"])

    def test_cli_validation_errors(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = analyze_run.main(
                ["--run-dir", "/does/not/exist", "--init-tags"]
            )
        self.assertEqual(rc, 2)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run(Path(tmp) / "run", [self.random_res])
            missing_tags = Path(tmp) / "missing.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = analyze_run.main(
                    ["--run-dir", str(run_dir), "--tags-file", str(missing_tags)]
                )
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
