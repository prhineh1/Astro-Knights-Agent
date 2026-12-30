"""Unit tests for the deterministic decision-prompt serializer and pruning."""

from __future__ import annotations

from dataclasses import replace
import unittest

from astro_knights_engine import (
    BossCardType,
    BossPhase,
    GameOutcome,
    GameState,
    HeuristicAgent,
    MinionInstance,
    PendingOption,
    PendingResolution,
    RandomAgent,
    TurnEffect,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
)

from astro_knights_agent import (
    prune_legal_actions,
    serialize_board_state,
    serialize_decision_prompt,
)


def _advance_to_phase(state: GameState, target_phase: TurnPhase, *, seed: int = 1) -> GameState:
    agent = HeuristicAgent()
    cur = state
    steps = 0
    while cur.phase != target_phase or cur.pending_resolution is not None:
        if cur.outcome != GameOutcome.IN_PROGRESS or steps > 200:
            raise AssertionError(f"Could not reach {target_phase!r} from seed {seed}")
        legal = get_legal_actions(cur)
        cur = apply_action(cur, agent.select_action(cur, legal))
        steps += 1
    return cur


class TestPromptSerializer(unittest.TestCase):
    def test_deterministic_serialization_and_bijection(self) -> None:
        state = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        legal = get_legal_actions(state)

        prompt_a = serialize_decision_prompt(state, legal)
        prompt_b = serialize_decision_prompt(state)

        self.assertEqual(prompt_a.text, prompt_b.text)
        self.assertEqual(prompt_a.number_to_action_id, prompt_b.number_to_action_id)
        self.assertEqual(prompt_a.action_id_to_number, prompt_b.action_id_to_number)
        self.assertEqual(prompt_a.actions, prompt_b.actions)
        self.assertEqual(prompt_a.raw_legal_action_count, len(legal))

        expected_numbers = list(range(1, len(prompt_a.actions) + 1))
        self.assertEqual(sorted(prompt_a.number_to_action_id.keys()), expected_numbers)
        self.assertEqual(len(prompt_a.action_id_to_number), len(expected_numbers))

        legal_ids = {a.action_id for a in legal}
        for num, aid in prompt_a.number_to_action_id.items():
            self.assertIn(aid, legal_ids)
            self.assertEqual(prompt_a.action_id_for_number(num), aid)
            self.assertEqual(prompt_a.number_for_action_id(aid), num)

    def test_ordered_discard_piles_and_deck_sizes(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=7), TurnPhase.PLAYER_MAIN)
        player = base.players[0]
        card_defs = {c.id: c for c in base.card_catalog}
        boss_defs = {c.id: c for c in base.boss_card_catalog}

        # Pull distinct cards from player.deck into discard_pile in a known exact order.
        self.assertGreaterEqual(len(player.deck), 3)
        c0, c1, c2 = player.deck[0], player.deck[1], player.deck[2]
        # Ensure discard has an explicit bottom-to-top sequence: c0 (next drawn), c1, c2 (top).
        new_player = replace(
            player,
            deck=player.deck[3:],
            discard_pile=(c0, c1, c2),
        )
        # Also populate side_discard_pile with two distinct boss side-deck cards.
        side_cards = base.boss.side_deck
        self.assertGreaterEqual(len(side_cards), 2)
        s0, s1 = side_cards[0], side_cards[1]
        new_boss = replace(
            base.boss,
            side_deck=side_cards[2:],
            side_discard_pile=(s0, s1),
        )
        # Put two turn-order cards in discard pile.
        to_deck = base.turn_order_pool.deck
        t0, t1 = to_deck[0], to_deck[1]
        new_pool = replace(
            base.turn_order_pool,
            deck=to_deck[2:],
            discard_pile=(t0, t1),
        )
        state = replace(base, players=(new_player,), boss=new_boss, turn_order_pool=new_pool)

        snapshot = serialize_board_state(state)

        # Player discard preserves exact bottom->top sequence and remaining deck count.
        expected_player_order = ", ".join(card_defs[c.card_id].name for c in (c0, c1, c2))
        self.assertIn(
            f"Player Deck: {len(new_player.deck)} remaining | "
            f"Player Discard (bottom->top, next drawn first, 3): {expected_player_order}",
            snapshot,
        )

        # Boss discard preserves exact bottom->top sequence and remaining deck count.
        expected_boss_order = ", ".join(boss_defs[c.card_id].name for c in state.boss.discard_pile)
        self.assertIn(
            f"Boss Deck: {len(state.boss.deck)} remaining | "
            f"Boss Discard (bottom->top, {len(state.boss.discard_pile)}): {expected_boss_order}",
            snapshot,
        )

        # Droid side discard preserves exact bottom->top sequence.
        expected_side_order = ", ".join(boss_defs[c.card_id].name for c in (s0, s1))
        self.assertIn(
            f"Droid Side Deck ({new_boss.side_deck_id}): {len(new_boss.side_deck)} remaining | "
            f"Droid Discard (bottom->top, 2): {expected_side_order}",
            snapshot,
        )

        # Turn-order discard preserves exact bottom->top sequence.
        expected_to_order = f"{t0.label}, {t1.label}"
        self.assertIn(
            f"Discard (bottom->top, 2): {expected_to_order}",
            snapshot,
        )

    def test_max_discard_cards_keeps_next_drawn_player_cards(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=9), TurnPhase.PLAYER_MAIN)
        player = base.players[0]
        card_defs = {c.id: c for c in base.card_catalog}
        ordered = player.deck[:4]
        new_player = replace(player, deck=player.deck[4:], discard_pile=ordered)
        state = replace(base, players=(new_player,))

        snapshot = serialize_board_state(state, max_discard_cards=2)
        first_two = ", ".join(card_defs[c.card_id].name for c in ordered[:2])
        self.assertIn(f"{first_two}, ... (+2 newer on top)", snapshot)

    def test_board_snapshot_includes_all_required_sections(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=11), TurnPhase.PLAYER_MAIN)
        player = base.players[0]
        card_defs = {c.id: c for c in base.card_catalog}

        # Give the player an active effect, exhausted status? Let's test exhausted + active effect + level 2 + droid.
        lvl2_token = next(t for t in base.boss.level_tokens if t.level == 2).normal
        droid_card = next(
            c for c in base.boss.side_deck if c.card_type == BossCardType.MINION_DROID
        )
        droid_def = next(d for d in base.boss_card_catalog if d.id == droid_card.card_id)
        minion = MinionInstance(
            instance_id=droid_card.instance_id,
            card_id=droid_card.card_id,
            card_number=droid_card.card_number,
            set_id=droid_card.set_id,
            name=droid_def.name,
            card_type=droid_card.card_type,
            current_health=droid_def.health or 2,
            max_health=droid_def.health or 2,
            entered_play_turn=base.turn_number,
            keywords=droid_card.keywords,
        )
        effect = TurnEffect(
            effect_id="test_eff",
            source_card_id="power_core",
            set_id=base.core_set_id,
            description="Next weapon deals +1 damage",
            remaining_uses=1,
        )
        new_boss = replace(
            base.boss,
            level=2,
            active_level_token=lvl2_token,
            side_deck=tuple(c for c in base.boss.side_deck if c.instance_id != droid_card.instance_id),
            minions_in_play=(minion,),
        )
        new_player = replace(
            player,
            health=0,
            is_exhausted=True,
            energy=4,
            power=1,
            active_effects=(effect,),
        )
        pending = PendingResolution(
            decision_id="d1",
            set_id=base.core_set_id,
            source_id="power_core",
            prompt="Choose a target to deal 2 damage.",
            kind="choose_damage_target",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(option_id="dmg:2:boss", label="Target Boss", kind="deal_damage_target", data=(("amount", 2), ("peacekeeper", False), ("target", "boss"))),
            ),
        )
        state = replace(base, players=(new_player,), boss=new_boss, pending_resolution=pending)
        snapshot = serialize_board_state(state)

        self.assertIn(f"Turn {state.turn_number} | Phase: player_main", snapshot)
        self.assertIn("Pending [choose_damage_target] (source: power_core, return: player_main): Choose a target to deal 2 damage.", snapshot)
        self.assertIn(f"Boss: {new_boss.name} | HP: {new_boss.health} | Level: 2/{new_boss.max_level} | Boss Phase: {BossPhase.INACTIVE.value}", snapshot)
        self.assertIn("Active Level Token (L2, normal)", snapshot)
        self.assertIn(f"Droids: 1/{new_boss.minion_loss_threshold}", snapshot)
        self.assertIn(f"{minion.name} (Droid,", snapshot)
        # During BossPhase.INACTIVE (Player turn), per-turn Boss activation flags are ignored.
        self.assertIn(", ready, [instant])", snapshot)
        self.assertNotIn("summoned this turn", snapshot)

        # During an active Boss phase, stale/live per-turn states are shown accurately.
        activated_minion = replace(minion, instance_id=f"{minion.instance_id}_act", has_activated_this_turn=True)
        boss_active_state = replace(
            state,
            phase=TurnPhase.BOSS_DRAW,
            active_player_id=None,
            boss=replace(
                new_boss,
                active_phase=BossPhase.DRAW,
                minions_in_play=(minion, activated_minion),
            ),
        )
        boss_snapshot = serialize_board_state(boss_active_state)
        self.assertIn("summoned this turn", boss_snapshot)
        self.assertIn("activated", boss_snapshot)
        self.assertIn(f"Homeworld: {state.homeworld.name} | HP: {state.homeworld.health}/{state.homeworld.max_health} | Power: {state.homeworld.power}/{state.homeworld.max_power}", snapshot)
        self.assertIn("Status: EXHAUSTED", snapshot)
        self.assertIn("Energy: 4", snapshot)
        self.assertIn("Active Effects: Next weapon deals +1 damage (1 use left)", snapshot)

        # Verify all 6 supply decks appear with top card name, type/tags, cost, count, overcharge.
        self.assertEqual(len(state.market_row.supply_decks), 6)
        for deck in state.market_row.supply_decks:
            top = deck.top_card
            assert top is not None
            top_name = card_defs[top.card_id].name
            oc = "overcharge: yes" if deck.overcharge_enabled else "overcharge: no"
            self.assertIn(f"- {deck.deck_id.value}: {top_name} ({top.card_type.value}, cost {top.cost}", snapshot)
            self.assertIn(f"| {len(deck.cards)} left | {oc}", snapshot)

    def test_empty_supply_deck_serialization(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=3), TurnPhase.PLAYER_MAIN)
        target_deck = base.market_row.supply_decks[0]
        empty_deck = replace(target_deck, cards=())
        new_market = replace(
            base.market_row,
            supply_decks=(empty_deck,) + base.market_row.supply_decks[1:],
            destroyed_supply_cards=target_deck.cards,
        )
        state = replace(base, market_row=new_market)
        snapshot = serialize_board_state(state)
        self.assertIn(f"- {target_deck.deck_id.value}: EMPTY | 0 left | overcharge: n/a", snapshot)

    def test_pruning_merges_identical_player_draw_copies_and_preserves_distinct_orders(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        player = base.players[0]
        power_cores = [c for c in player.hand if c.card_id == "power_core"]
        galvanics = [c for c in player.hand if c.card_id == "galvanic_current"]
        self.assertGreaterEqual(len(power_cores), 2)
        self.assertEqual(len(galvanics), 1)

        # Move power cores and galvanic current into play_area for PLAYER_DRAW discard ordering.
        moved_ids = {c.instance_id for c in power_cores} | {galvanics[0].instance_id}
        draw_player = replace(
            player,
            hand=tuple(c for c in player.hand if c.instance_id not in moved_ids),
            play_area=tuple(power_cores) + tuple(galvanics),
        )
        draw_state = replace(base, phase=TurnPhase.PLAYER_DRAW, players=(draw_player,))
        legal = get_legal_actions(draw_state)
        pruned = prune_legal_actions(draw_state, legal)

        # All identical Power Core copies collapse to 1, while Galvanic Current stays separate!
        self.assertEqual(len(pruned.kept), 2)
        self.assertEqual(len(pruned.pruned_actions), len(power_cores) - 1)
        kept_source_ids = [item.action.source_id for item in pruned.kept]
        self.assertEqual(kept_source_ids, ["power_core", "galvanic_current"])

        # Canonical representative is the lexicographically smallest action_id.
        pc_item = pruned.kept[0]
        expected_pc_ids = tuple(sorted(f"discard_played:{c.instance_id}" for c in power_cores))
        self.assertEqual(pc_item.equivalent_action_ids, expected_pc_ids)
        self.assertEqual(pc_item.action.action_id, expected_pc_ids[0])
        self.assertIn(f"({len(power_cores)} identical copies)", pc_item.label)

    def test_pruning_never_merges_distinct_discard_pile_positions(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        player = base.players[0]
        pcs = [c for c in player.hand if c.card_id == "power_core"][:2]
        other = next(c for c in player.hand if c.card_id == "galvanic_current")
        moved_ids = {pcs[0].instance_id, pcs[1].instance_id, other.instance_id}

        # Place two identical Power Cores at different discard positions: index 0 and index 2.
        new_player = replace(
            player,
            hand=tuple(c for c in player.hand if c.instance_id not in moved_ids),
            discard_pile=(pcs[0], other, pcs[1]),
        )
        opts = (
            PendingOption(
                option_id=f"destroy_discard:{pcs[0].instance_id}",
                label="Destroy Power Core (discard)",
                kind="destroy_discard_card",
                data=(("instance_id", pcs[0].instance_id),),
            ),
            PendingOption(
                option_id=f"destroy_discard:{other.instance_id}",
                label="Destroy Galvanic Current (discard)",
                kind="destroy_discard_card",
                data=(("instance_id", other.instance_id),),
            ),
            PendingOption(
                option_id=f"destroy_discard:{pcs[1].instance_id}",
                label="Destroy Power Core (discard)",
                kind="destroy_discard_card",
                data=(("instance_id", pcs[1].instance_id),),
            ),
            PendingOption(option_id="destroy_hd:skip", label="Skip", kind="skip"),
        )
        pending = PendingResolution(
            decision_id="destroy_hd_test",
            set_id=base.core_set_id,
            source_id="test",
            prompt="You may destroy a card in your hand or discard pile.",
            kind="optional_destroy_hand_or_discard",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=opts,
        )
        state = replace(base, players=(new_player,), pending_resolution=pending)
        prompt = serialize_decision_prompt(state)

        # ALL 4 options must remain unpruned because positions 1/3 and 3/3 affect future draws!
        self.assertEqual(len(prompt.actions), 4)
        self.assertEqual(len(prompt.pruned_actions), 0)
        self.assertIn("discard pos 1/3, next drawn", prompt.legal_actions_text)
        self.assertIn("discard pos 3/3", prompt.legal_actions_text)

    def test_pruning_merges_equivalent_minions_only_when_state_matches(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        droid_def = next(d for d in base.boss_card_catalog if d.id == "combat_droid_004")
        droids = [c for c in base.boss.side_deck if c.card_id == "combat_droid_004"]
        self.assertGreaterEqual(len(droids), 3)
        c0, c1, c2 = droids[0], droids[1], droids[2]
        m0 = MinionInstance(
            instance_id=c0.instance_id,
            card_id=c0.card_id,
            card_number=c0.card_number,
            set_id=c0.set_id,
            name=droid_def.name,
            card_type=c0.card_type,
            current_health=2,
            max_health=2,
            entered_play_turn=base.turn_number - 1,
            keywords=c0.keywords,
        )
        m1 = MinionInstance(
            instance_id=c1.instance_id,
            card_id=c1.card_id,
            card_number=c1.card_number,
            set_id=c1.set_id,
            name=droid_def.name,
            card_type=c1.card_type,
            current_health=2,
            max_health=2,
            entered_play_turn=base.turn_number - 1,
            keywords=c1.keywords,
        )
        # Third droid entered THIS turn -> cannot activate yet, NOT equivalent to m0/m1!
        m2 = MinionInstance(
            instance_id=c2.instance_id,
            card_id=c2.card_id,
            card_number=c2.card_number,
            set_id=c2.set_id,
            name=droid_def.name,
            card_type=c2.card_type,
            current_health=2,
            max_health=2,
            entered_play_turn=base.turn_number,
            keywords=c2.keywords,
        )
        used = {c0.instance_id, c1.instance_id, c2.instance_id}
        new_boss = replace(
            base.boss,
            side_deck=tuple(c for c in base.boss.side_deck if c.instance_id not in used),
            minions_in_play=(m0, m1, m2),
        )
        opts = (
            PendingOption(option_id="dmg:2:boss", label="Target Boss", kind="deal_damage_target", data=(("amount", 2), ("peacekeeper", False), ("target", "boss"))),
            PendingOption(option_id=f"dmg:2:minion:{m0.instance_id}", label=f"Target {m0.name} (2/2 HP)", kind="deal_damage_target", data=(("amount", 2), ("instance_id", m0.instance_id), ("peacekeeper", False), ("target", "minion"))),
            PendingOption(option_id=f"dmg:2:minion:{m1.instance_id}", label=f"Target {m1.name} (2/2 HP)", kind="deal_damage_target", data=(("amount", 2), ("instance_id", m1.instance_id), ("peacekeeper", False), ("target", "minion"))),
            PendingOption(option_id=f"dmg:2:minion:{m2.instance_id}", label=f"Target {m2.name} (2/2 HP)", kind="deal_damage_target", data=(("amount", 2), ("instance_id", m2.instance_id), ("peacekeeper", False), ("target", "minion"))),
        )
        pending = PendingResolution(
            decision_id="dmg_test",
            set_id=base.core_set_id,
            source_id="test",
            prompt="Choose a target to deal 2 damage.",
            kind="choose_damage_target",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=opts,
        )
        # During BossPhase.INACTIVE (Player turn), stale Boss-turn activation flags
        # and entered_play_turn are ignored so all identical-HP copies merge.
        inactive_m0 = replace(m0, has_activated_this_turn=True)
        inactive_boss = replace(new_boss, active_phase=BossPhase.INACTIVE, minions_in_play=(inactive_m0, m1, m2))
        inactive_state = replace(base, boss=inactive_boss, pending_resolution=pending)
        inactive_pruned = prune_legal_actions(inactive_state, get_legal_actions(inactive_state))
        self.assertEqual(len(inactive_pruned.kept), 2)
        self.assertEqual(len(inactive_pruned.pruned_actions), 2)
        self.assertIn("(3 identical targets)", inactive_pruned.kept[1].label)

        # During an active Boss phase, m0 and m1 merge while m2 (entered this turn) stays separate,
        # and unpruned minion labels include activation state to remain distinguishable.
        active_boss = replace(new_boss, active_phase=BossPhase.MAIN)
        state = replace(base, phase=TurnPhase.BOSS_MAIN, active_player_id=None, boss=active_boss, pending_resolution=pending)
        pruned = prune_legal_actions(state, get_legal_actions(state))

        # Boss + merged (m0, m1) + distinct m2 (entered this turn) = 3 choices.
        self.assertEqual(len(pruned.kept), 3)
        self.assertEqual(len(pruned.pruned_actions), 1)
        minion_labels = [item.label for item in pruned.kept[1:]]
        self.assertIn(f"Target {m0.name} (2/2 HP) [ready] (2 identical targets)", minion_labels)
        self.assertIn(f"Target {m2.name} (2/2 HP) [summoned this turn]", minion_labels)

    def test_pruning_ignores_label_for_identical_pending_options(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        # Mirrors or_nova_cloud when len(player.equipped_weapons) == 2.
        same_pending = PendingResolution(
            decision_id="nova_same",
            set_id=base.core_set_id,
            source_id="nova_cloud",
            prompt="Nova Cloud: choose one option.",
            kind="choose_or",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(
                    option_id="nova_cloud:flat",
                    label="Gain 2 energy",
                    kind="gain_energy_opt",
                    data=(("amount", 2),),
                ),
                PendingOption(
                    option_id="nova_cloud:weapons",
                    label="Gain 2 energy (1 per equipped Weapon)",
                    kind="gain_energy_opt",
                    data=(("amount", 2),),
                ),
            ),
        )
        same_state = replace(base, pending_resolution=same_pending)
        same_pruned = prune_legal_actions(same_state, get_legal_actions(same_state))
        self.assertEqual(len(same_pruned.kept), 1)
        self.assertEqual(len(same_pruned.pruned_actions), 1)
        self.assertEqual(same_pruned.kept[0].action.action_id, "nova_cloud:flat")

        diff_pending = replace(
            same_pending,
            decision_id="nova_diff",
            options=(
                same_pending.options[0],
                PendingOption(
                    option_id="nova_cloud:weapons",
                    label="Gain 3 energy (1 per equipped Weapon)",
                    kind="gain_energy_opt",
                    data=(("amount", 3),),
                ),
            ),
        )
        diff_state = replace(base, pending_resolution=diff_pending)
        diff_pruned = prune_legal_actions(diff_state, get_legal_actions(diff_state))
        self.assertEqual(len(diff_pruned.kept), 2)
        self.assertEqual(len(diff_pruned.pruned_actions), 0)

    def test_pruning_lvl3_pick_droid_merges_same_card_id(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        side = base.boss.side_deck
        same_pair = [c for c in side if c.card_id == "combat_droid_004"][:2]
        diff_other = next(c for c in side if c.card_id != "combat_droid_004")
        revealed = (same_pair[0], same_pair[1], diff_other)
        revealed_ids = ",".join(c.instance_id for c in revealed)
        boss = replace(
            base.boss,
            active_phase=BossPhase.DRAW,
            side_deck=revealed + tuple(c for c in side if c.instance_id not in {r.instance_id for r in revealed}),
        )
        pending = PendingResolution(
            decision_id="lvl3_pick_test",
            set_id=base.core_set_id,
            source_id="level_3",
            prompt="Level 3: choose 1 revealed Droid to place into play.",
            kind="level_3_pick_droid",
            return_phase=TurnPhase.BOSS_DRAW,
            options=tuple(
                PendingOption(
                    option_id=f"lvl3_pick:{c.instance_id}",
                    label=f"Place {c.card_id} ({c.instance_id}) into play",
                    kind="lvl3_pick_droid",
                    data=(("pick_id", c.instance_id), ("revealed_ids", revealed_ids)),
                )
                for c in revealed
            ),
        )
        state = replace(base, phase=TurnPhase.BOSS_DRAW, active_player_id=None, boss=boss, pending_resolution=pending)
        pruned = prune_legal_actions(state, get_legal_actions(state))
        self.assertEqual(len(pruned.kept), 2)
        self.assertEqual(len(pruned.pruned_actions), 1)

    def test_pruning_reorder_keeps_distinct_and_merges_identical(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        side = base.boss.side_deck
        same_pair = [c for c in side if c.card_id == "combat_droid_004"][:2]
        diff_other = next(c for c in side if c.card_id != "combat_droid_004")

        # Distinct cards on top of side_deck -> both reorder choices must be preserved.
        c0, c1 = same_pair[0], diff_other
        diff_boss = replace(
            base.boss,
            side_deck=(c0, c1) + tuple(c for c in side if c.instance_id not in {c0.instance_id, c1.instance_id}),
        )
        diff_pending = PendingResolution(
            decision_id="lvl3_diff",
            set_id=base.core_set_id,
            source_id="level_3",
            prompt="Order remaining 2 Droids on top of Droid deck.",
            kind="level_3_reorder_droids",
            return_phase=TurnPhase.BOSS_DRAW,
            options=(
                PendingOption(option_id="lvl3_order:0_1", label="Top: A, Second: B", kind="lvl3_reorder", data=(("first_id", c0.instance_id), ("second_id", c1.instance_id))),
                PendingOption(option_id="lvl3_order:1_0", label="Top: B, Second: A", kind="lvl3_reorder", data=(("first_id", c1.instance_id), ("second_id", c0.instance_id))),
            ),
        )
        diff_state = replace(base, boss=diff_boss, pending_resolution=diff_pending)
        diff_pruned = prune_legal_actions(diff_state, get_legal_actions(diff_state))
        self.assertEqual(len(diff_pruned.kept), 2)
        self.assertEqual(len(diff_pruned.pruned_actions), 0)

        # Identical card_ids on top of side_deck -> reorder choices collapse to 1.
        s0, s1 = same_pair[0], same_pair[1]
        same_boss = replace(
            base.boss,
            side_deck=(s0, s1) + tuple(c for c in side if c.instance_id not in {s0.instance_id, s1.instance_id}),
        )
        same_pending = PendingResolution(
            decision_id="lvl3_same",
            set_id=base.core_set_id,
            source_id="level_3",
            prompt="Order remaining 2 Droids on top of Droid deck.",
            kind="level_3_reorder_droids",
            return_phase=TurnPhase.BOSS_DRAW,
            options=(
                PendingOption(option_id="lvl3_order:0_1", label="Top: A1, Second: A2", kind="lvl3_reorder", data=(("first_id", s0.instance_id), ("second_id", s1.instance_id))),
                PendingOption(option_id="lvl3_order:1_0", label="Top: A2, Second: A1", kind="lvl3_reorder", data=(("first_id", s1.instance_id), ("second_id", s0.instance_id))),
            ),
        )
        same_state = replace(base, boss=same_boss, pending_resolution=same_pending)
        same_pruned = prune_legal_actions(same_state, get_legal_actions(same_state))
        self.assertEqual(len(same_pruned.kept), 1)
        self.assertEqual(len(same_pruned.pruned_actions), 1)
        self.assertIn("(identical cards)", same_pruned.kept[0].label)

    def test_pruning_representative_is_invariant_to_input_order(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        legal = get_legal_actions(base)
        pruned_fwd = prune_legal_actions(base, legal)
        pruned_rev = prune_legal_actions(base, list(reversed(legal)))

        self.assertEqual(
            {item.action.action_id for item in pruned_fwd.kept},
            {item.action.action_id for item in pruned_rev.kept},
        )
        self.assertEqual(
            {a.action_id for a in pruned_fwd.pruned_actions},
            {a.action_id for a in pruned_rev.pruned_actions},
        )

    def test_terminal_and_invalid_inputs_raise(self) -> None:
        state = build_initial_mvp_state(rng_seed=1)
        agent = HeuristicAgent()
        while state.outcome == GameOutcome.IN_PROGRESS:
            state = apply_action(state, agent.select_action(state, get_legal_actions(state)))

        with self.assertRaises(ValueError):
            serialize_decision_prompt(state)

        live = build_initial_mvp_state(rng_seed=1)
        with self.assertRaises(ValueError):
            serialize_decision_prompt(live, [])
        with self.assertRaises(ValueError):
            serialize_board_state(live, max_discard_cards=0)
        dup_action = get_legal_actions(live)[0]
        with self.assertRaises(ValueError):
            prune_legal_actions(live, [dup_action, dup_action])

    def test_end_to_end_every_decision_point_across_multiple_seeds(self) -> None:
        """Smoke/invariant check across full solo playouts using RandomAgent & HeuristicAgent."""
        for seed in (0, 3, 12):
            for agent in (HeuristicAgent(), RandomAgent(seed=seed)):
                with self.subTest(seed=seed, agent=agent.name):
                    state = build_initial_mvp_state(rng_seed=seed)
                    steps = 0
                    while state.outcome == GameOutcome.IN_PROGRESS and steps < 500:
                        legal = get_legal_actions(state)
                        legal_ids = {a.action_id for a in legal}
                        prompt = serialize_decision_prompt(state, legal)

                        # Every prompt option resolves cleanly to a legal engine action_id.
                        self.assertGreaterEqual(len(prompt.actions), 1)
                        self.assertLessEqual(len(prompt.actions), len(legal))
                        self.assertEqual(
                            len(prompt.actions) + len(prompt.pruned_actions),
                            len(legal),
                        )
                        for item in prompt.actions:
                            aid = prompt.action_id_for_number(item.number)
                            self.assertIn(aid, legal_ids)
                            self.assertEqual(prompt.number_for_action_id(aid), item.number)

                        # Determinism check for every decision point.
                        self.assertEqual(prompt.text, serialize_decision_prompt(state, legal).text)

                        chosen = agent.select_action(state, legal)
                        state = apply_action(state, chosen)
                        steps += 1


if __name__ == "__main__":
    unittest.main()
