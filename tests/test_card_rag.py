"""Unit tests for the minimal verbatim card-text RAG context injector."""

from __future__ import annotations

from dataclasses import replace
import unittest

from astro_knights_engine import (
    BossCardType,
    BossPhase,
    BossTrigger,
    BossTriggerTiming,
    CardInstance,
    Difficulty,
    GameOutcome,
    GameState,
    HeuristicAgent,
    MinionInstance,
    PendingEffect,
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
    retrieve_card_context,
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


class TestCardRag(unittest.TestCase):
    def test_covers_hand_equipped_play_area_market_and_boss_verbatim(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        card_defs = {c.id: c for c in base.card_catalog}
        boss_defs = {c.id: c for c in base.boss_card_catalog}
        kw_defs = {k.id: k for k in base.keywords}

        player = base.players[0]
        # Put a card in equipped_weapons and one in play_area so every active player zone is populated.
        blaster = next(c for c in player.hand if c.card_id == "blaster")
        galvanic = next(c for c in player.hand if c.card_id == "galvanic_current")
        remaining_hand = tuple(
            c for c in player.hand if c.instance_id not in {blaster.instance_id, galvanic.instance_id}
        )
        new_player = replace(
            player,
            hand=remaining_hand,
            equipped_weapons=(blaster,),
            play_area=(galvanic,),
        )

        # Put a minion in play, a boss card in discard, a droid in side discard, and activate level 2.
        droid_cards = [c for c in base.boss.side_deck if c.card_type == BossCardType.MINION_DROID]
        m_card, side_disc_card = droid_cards[0], droid_cards[1]
        m_def = boss_defs[m_card.card_id]
        minion = MinionInstance(
            instance_id=m_card.instance_id,
            card_id=m_card.card_id,
            card_number=m_card.card_number,
            set_id=m_card.set_id,
            name=m_def.name,
            card_type=m_card.card_type,
            current_health=m_def.health or 2,
            max_health=m_def.health or 2,
            entered_play_turn=base.turn_number,
            keywords=m_card.keywords,
        )
        lvl2_tok = next(t for t in base.boss.level_tokens if t.level == 2).normal
        all_boss = base.boss.deck + base.boss.discard_pile
        self.assertGreaterEqual(len(all_boss), 1)
        boss_disc_card = all_boss[0]
        remaining_boss_deck = all_boss[1:]
        pending_trig = BossTrigger(
            trigger_id="test_trig",
            set_id=base.core_set_id,
            timing=BossTriggerTiming.ACTIVATE,
            source_id=boss_disc_card.card_id,
            text="Test unresolved boss trigger text.",
            keywords=("destroy",),
            resolved=False,
        )
        resolved_trig = BossTrigger(
            trigger_id="done_trig",
            set_id=base.core_set_id,
            timing=BossTriggerTiming.INSTANT,
            source_id="siege_automaton",
            text="Already resolved trigger.",
            keywords=(),
            resolved=True,
        )
        new_boss = replace(
            base.boss,
            level=2,
            active_level_token=lvl2_tok,
            deck=remaining_boss_deck,
            discard_pile=(boss_disc_card,),
            side_deck=tuple(
                c
                for c in base.boss.side_deck
                if c.instance_id not in {m_card.instance_id, side_disc_card.instance_id}
            ),
            side_discard_pile=(side_disc_card,),
            minions_in_play=(minion,),
            pending_triggers=(pending_trig, resolved_trig),
        )
        state = replace(base, players=(new_player,), boss=new_boss)

        rag = retrieve_card_context(state)

        # Every active player card appears verbatim with full metadata.
        expected_player_ids = {
            *(c.card_id for c in new_player.hand),
            *(c.card_id for c in new_player.equipped_weapons),
            *(c.card_id for c in new_player.play_area),
            *(
                d.top_card.card_id
                for d in state.market_row.supply_decks
                if not d.is_empty and d.top_card is not None
            ),
        }
        got_player_ids = [e.card_id for e in rag.player_cards]
        self.assertEqual(len(got_player_ids), len(set(got_player_ids)))
        self.assertEqual(set(got_player_ids), expected_player_ids)
        for entry in rag.player_cards:
            cdef = card_defs[entry.card_id]
            self.assertEqual(entry.name, cdef.name)
            self.assertEqual(entry.card_type, cdef.card_type.value)
            self.assertEqual(entry.cost, cdef.cost)
            self.assertEqual(entry.set_id, cdef.set_id)
            self.assertEqual(entry.keywords, cdef.keywords)
            self.assertEqual(entry.text, cdef.text)
            # Verbatim substring fidelity (including multiline card text).
            self.assertIn(cdef.text, rag.text)

        # Every active boss card appears verbatim with full metadata.
        expected_boss_ids = {minion.card_id, boss_disc_card.card_id, side_disc_card.card_id}
        got_boss_ids = [e.card_id for e in rag.boss_cards]
        self.assertEqual(len(got_boss_ids), len(set(got_boss_ids)))
        self.assertEqual(set(got_boss_ids), expected_boss_ids)
        for bentry in rag.boss_cards:
            bcdef = boss_defs[bentry.card_id]
            self.assertEqual(bentry.name, bcdef.name)
            self.assertEqual(bentry.card_type, bcdef.card_type.value)
            self.assertEqual(bentry.health, bcdef.health)
            self.assertEqual(bentry.set_id, bcdef.set_id)
            self.assertEqual(bentry.keywords, bcdef.keywords)
            self.assertEqual(bentry.text, bcdef.text)
            self.assertIn(bcdef.text, rag.text)

        # Abilities and boss rules/tokens/triggers are verbatim.
        self.assertEqual(len(rag.abilities), 2)
        self.assertIn(new_player.ability.text, rag.text)
        self.assertIn(state.homeworld.ability.text, rag.text)
        for rule in new_boss.rules:
            self.assertIn(rule, rag.text)
        self.assertEqual(rag.boss_rules.active_level_token, lvl2_tok)
        assert lvl2_tok.instant_text is not None
        self.assertIn(lvl2_tok.instant_text, rag.text)
        self.assertIn(new_boss.exhaust_trigger.text, rag.text)
        self.assertIn(pending_trig.text, rag.text)
        self.assertNotIn(resolved_trig.text, rag.text)

        # Every keyword referenced by injected cards/abilities/rules has its exact definition.
        got_kw_ids = [k.id for k in rag.keywords]
        self.assertEqual(len(got_kw_ids), len(set(got_kw_ids)))
        expected_kw_ids: set[str] = {"power_up", "attack", "instant", "destroy"}
        expected_kw_ids.update(new_boss.exhaust_trigger.keywords)
        for cid in expected_player_ids:
            expected_kw_ids.update(card_defs[cid].keywords)
        for bcid in expected_boss_ids:
            expected_kw_ids.update(boss_defs[bcid].keywords)
        self.assertTrue(expected_kw_ids.issubset(set(got_kw_ids)))
        for kw_entry in rag.keywords:
            kdef = kw_defs[kw_entry.id]
            self.assertEqual(kw_entry.name, kdef.name)
            self.assertEqual(kw_entry.set_id, kdef.set_id)
            self.assertEqual(kw_entry.description, kdef.description)
            self.assertIn(kdef.description, rag.text)

    def test_deduplicates_repeated_copies_and_excludes_unreferenced_cards(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=7), TurnPhase.PLAYER_MAIN)
        card_defs = {c.id: c for c in base.card_catalog}
        # Construct synthetic minimal state with repeated Power Cores / Blasters,
        # an unreferenced card only in player.deck, one only in player.discard_pile,
        # and an unreferenced non-top card in a market supply deck.
        fusion_def = card_defs["fusion_sniper"]
        quantum_def = card_defs["quantum_hack"]
        scatter_def = card_defs["scatterbeam"]
        pc_def = card_defs["power_core"]
        bl_def = card_defs["blaster"]

        def _make_inst(cdef, suffix: str) -> CardInstance:
            return CardInstance(
                instance_id=f"{cdef.id}_{suffix}",
                card_id=cdef.id,
                card_number=cdef.card_number,
                set_id=cdef.set_id,
                card_type=cdef.card_type,
                cost=cdef.cost,
                keywords=cdef.keywords,
            )

        pc1, pc2, pc3 = _make_inst(pc_def, "1"), _make_inst(pc_def, "2"), _make_inst(pc_def, "3")
        bl1, bl2 = _make_inst(bl_def, "1"), _make_inst(bl_def, "2")
        deck_only = _make_inst(fusion_def, "deck")
        discard_only = _make_inst(quantum_def, "disc")
        non_top_market = _make_inst(scatter_def, "nontop")

        player = replace(
            base.players[0],
            hand=(pc1, pc2, pc3, bl1),
            equipped_weapons=(bl2,),
            play_area=(),
            deck=(deck_only,),
            discard_pile=(discard_only,),
            active_effects=(),
        )
        # Keep only one non-empty supply deck matching its own deck_id, hiding non_top_market underneath.
        target_deck_idx = next(
            i for i, d in enumerate(base.market_row.supply_decks) if d.deck_id == scatter_def.supply_deck
        )
        top_cdef = next(
            c for c in base.card_catalog
            if c.supply_deck == scatter_def.supply_deck and c.id not in {scatter_def.id, fusion_def.id, quantum_def.id}
        )
        top_supply = _make_inst(top_cdef, "supply_top")
        supply_decks = []
        for i, d in enumerate(base.market_row.supply_decks):
            if i == target_deck_idx:
                supply_decks.append(replace(d, cards=(top_supply, non_top_market)))
            else:
                supply_decks.append(replace(d, cards=()))
        market = replace(base.market_row, supply_decks=tuple(supply_decks))

        # Put all boss cards into unrevealed deck/side_deck/destroyed_pile.
        all_boss = base.boss.deck + base.boss.discard_pile
        boss = replace(
            base.boss,
            level=1,
            active_level_token=None,
            deck=all_boss,
            discard_pile=(),
            side_deck=base.boss.side_deck[1:],
            side_discard_pile=(),
            minions_in_play=(),
            destroyed_pile=base.boss.side_deck[:1],
            pending_triggers=(),
        )
        state = replace(base, players=(player,), market_row=market, boss=boss)

        rag = retrieve_card_context(state)

        # 3 Power Cores -> 1 entry; 2 Blasters -> 1 entry; 1 visible supply top card.
        expected_ids = sorted({"blaster", "power_core", top_cdef.id})
        self.assertEqual([c.card_id for c in rag.player_cards], expected_ids)
        self.assertEqual(rag.text.count("id=power_core,"), 1)
        self.assertEqual(rag.text.count("id=blaster,"), 1)

        # Unreferenced player/market/boss cards must NOT be injected.
        for excluded_id in ("fusion_sniper", "quantum_hack", "scatterbeam"):
            self.assertNotIn(f"id={excluded_id},", rag.text)
            self.assertNotIn(card_defs[excluded_id].text, rag.text)
        self.assertEqual(rag.boss_cards, ())

        # Exact referenced keywords only (unreferenced keywords excluded).
        expected_kws = {"attack", "destroy", "energy", "exhausted", "power_up"} | set(top_cdef.keywords)
        got_kws = {k.id for k in rag.keywords}
        self.assertEqual(got_kws, expected_kws)

    def test_pending_resolution_includes_discard_and_revealed_boss_and_supply_cards(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        card_defs = {c.id: c for c in base.card_catalog}
        boss_defs = {c.id: c for c in base.boss_card_catalog}

        # 1. Discard-targeting pending resolution pulls targeted discard card + source_id + continuation.
        disc_target = CardInstance(
            instance_id="grav_hammer_disc",
            card_id="grav_hammer",
            card_number=card_defs["grav_hammer"].card_number,
            set_id=card_defs["grav_hammer"].set_id,
            card_type=card_defs["grav_hammer"].card_type,
            cost=card_defs["grav_hammer"].cost,
            keywords=card_defs["grav_hammer"].keywords,
        )
        other_disc = CardInstance(
            instance_id="fusion_sniper_disc",
            card_id="fusion_sniper",
            card_number=card_defs["fusion_sniper"].card_number,
            set_id=card_defs["fusion_sniper"].set_id,
            card_type=card_defs["fusion_sniper"].card_type,
            cost=card_defs["fusion_sniper"].cost,
            keywords=card_defs["fusion_sniper"].keywords,
        )
        player = replace(
            base.players[0],
            discard_pile=(disc_target, other_disc),
            active_effects=(
                TurnEffect(
                    effect_id="eff_1",
                    source_card_id="bio_converter",
                    set_id=base.core_set_id,
                    description="Active bio converter effect",
                ),
            ),
        )
        pending_disc = PendingResolution(
            decision_id="ret_test",
            set_id=base.core_set_id,
            source_id="mag_field",
            prompt="Return a weapon from discard.",
            kind="optional_return_weapon",
            return_phase=TurnPhase.PLAYER_MAIN,
            options=(
                PendingOption(
                    option_id=f"ret:{disc_target.instance_id}",
                    label="Return Grav Hammer",
                    kind="return_weapon_to_hand",
                    data=(("instance_id", disc_target.instance_id),),
                ),
                PendingOption(option_id="ret:skip", label="Skip", kind="skip"),
            ),
            continuation=(
                PendingEffect(
                    kind="draw_card",
                    set_id=base.core_set_id,
                    source_id="warp_thrower",
                ),
            ),
        )
        # Ensure none of grav_hammer, fusion_sniper, bio_converter, mag_field, warp_thrower are in market top.
        empty_market = replace(
            base.market_row,
            supply_decks=tuple(replace(d, cards=()) for d in base.market_row.supply_decks),
        )
        # Also include a synthetic non-top supply card reference via option instance_id.
        echo_def = card_defs["echo_ray"]
        hidden_supply = CardInstance(
            instance_id="echo_ray_hidden",
            card_id="echo_ray",
            card_number=echo_def.card_number,
            set_id=echo_def.set_id,
            card_type=echo_def.card_type,
            cost=echo_def.cost,
            keywords=echo_def.keywords,
        )
        echo_deck_idx = next(
            i for i, d in enumerate(base.market_row.supply_decks) if d.deck_id == echo_def.supply_deck
        )
        top_weapon_def = next(
            c for c in base.card_catalog
            if c.supply_deck == echo_def.supply_deck and c.id not in {"echo_ray", "grav_hammer", "fusion_sniper", "warp_thrower"}
        )
        dummy_top = CardInstance(
            instance_id="weapon_supply_top",
            card_id=top_weapon_def.id,
            card_number=top_weapon_def.card_number,
            set_id=top_weapon_def.set_id,
            card_type=top_weapon_def.card_type,
            cost=top_weapon_def.cost,
            keywords=top_weapon_def.keywords,
        )
        market_decks = []
        for i, d in enumerate(empty_market.supply_decks):
            if i == echo_deck_idx:
                market_decks.append(replace(d, cards=(dummy_top, hidden_supply)))
            else:
                market_decks.append(d)
        market = replace(empty_market, supply_decks=tuple(market_decks))
        pending_with_supply = replace(
            pending_disc,
            options=pending_disc.options
            + (
                PendingOption(
                    option_id="supply:echo",
                    label="Gain Echo Ray",
                    kind="synthetic_supply_target",
                    data=(("instance_id", hidden_supply.instance_id),),
                ),
            ),
        )
        state = replace(base, players=(player,), market_row=market, pending_resolution=pending_with_supply)
        rag = retrieve_card_context(state)
        got_ids = {c.card_id for c in rag.player_cards}
        for expected in ("grav_hammer", "bio_converter", "mag_field", "warp_thrower", "echo_ray"):
            self.assertIn(expected, got_ids)
        self.assertNotIn("fusion_sniper", got_ids)

        # 2. reorder_boss_top_two reveals boss.deck[:2] and excludes boss.deck[2:].
        distinct_boss_cards = []
        seen_bids: set[str] = set()
        for bcard in base.boss.deck + base.boss.discard_pile:
            if bcard.card_id not in seen_bids:
                distinct_boss_cards.append(bcard)
                seen_bids.add(bcard.card_id)
        self.assertGreaterEqual(len(distinct_boss_cards), 3)
        b0, b1, b2 = distinct_boss_cards[0], distinct_boss_cards[1], distinct_boss_cards[2]
        boss_reorder_state = replace(
            base,
            boss=replace(base.boss, deck=(b0, b1, b2), discard_pile=(), side_discard_pile=(), minions_in_play=()),
            pending_resolution=PendingResolution(
                decision_id="reorder_test",
                set_id=base.core_set_id,
                source_id="virtual_sentry",
                prompt="Reveal top two boss cards.",
                kind="reorder_boss_top_two",
                return_phase=TurnPhase.PLAYER_ATTACK,
                options=(
                    PendingOption(option_id="reorder:keep", label="Keep order", kind="boss_reorder", data=(("swap", False),)),
                    PendingOption(option_id="reorder:swap", label="Swap order", kind="boss_reorder", data=(("swap", True),)),
                ),
            ),
        )
        rag_boss = retrieve_card_context(boss_reorder_state)
        boss_ids = {c.card_id for c in rag_boss.boss_cards}
        self.assertEqual(boss_ids, {b0.card_id, b1.card_id})
        self.assertNotIn(b2.card_id, boss_ids)
        self.assertIn("virtual_sentry", {c.card_id for c in rag_boss.player_cards})
        self.assertIn(boss_defs[b0.card_id].text, rag_boss.text)
        self.assertIn(boss_defs[b1.card_id].text, rag_boss.text)

        # 3. lvl3_pick_droid with revealed_ids pulls all revealed droids, excluding unrevealed ones.
        distinct_droids = []
        seen_dids: set[str] = set()
        for scard in base.boss.side_deck:
            if scard.card_id not in seen_dids:
                distinct_droids.append(scard)
                seen_dids.add(scard.card_id)
        self.assertGreaterEqual(len(distinct_droids), 3)
        d0, d1, d2 = distinct_droids[0], distinct_droids[1], distinct_droids[2]
        lvl3_state = replace(
            base,
            phase=TurnPhase.BOSS_DRAW,
            active_player_id=None,
            boss=replace(
                base.boss,
                active_phase=BossPhase.DRAW,
                side_deck=(d0, d1, d2),
                discard_pile=(),
                side_discard_pile=(),
                minions_in_play=(),
            ),
            pending_resolution=PendingResolution(
                decision_id="lvl3_test",
                set_id=base.core_set_id,
                source_id="level_3",
                prompt="Pick a revealed droid.",
                kind="level_3_pick_droid",
                return_phase=TurnPhase.BOSS_DRAW,
                options=(
                    PendingOption(
                        option_id=f"pick:{d0.instance_id}",
                        label=d0.card_id,
                        kind="lvl3_pick_droid",
                        data=(("pick_id", d0.instance_id), ("revealed_ids", f"{d0.instance_id},{d1.instance_id}")),
                    ),
                ),
            ),
        )
        rag_lvl3 = retrieve_card_context(lvl3_state)
        self.assertEqual({c.card_id for c in rag_lvl3.boss_cards}, {d0.card_id, d1.card_id})
        self.assertNotIn(d2.card_id, {c.card_id for c in rag_lvl3.boss_cards})

        # 4. lvl3_reorder with first_id/second_id pulls both droids, excluding unrevealed ones.
        lvl3_reorder_state = replace(
            lvl3_state,
            pending_resolution=PendingResolution(
                decision_id="lvl3_reorder_test",
                set_id=base.core_set_id,
                source_id="level_3",
                prompt="Reorder remaining revealed droids.",
                kind="level_3_reorder_rest",
                return_phase=TurnPhase.BOSS_DRAW,
                options=(
                    PendingOption(
                        option_id="lvl3_order:0_1",
                        label=f"Top: {d0.card_id}, Second: {d1.card_id}",
                        kind="lvl3_reorder",
                        data=(("first_id", d0.instance_id), ("second_id", d1.instance_id)),
                    ),
                    PendingOption(
                        option_id="lvl3_order:1_0",
                        label=f"Top: {d1.card_id}, Second: {d0.card_id}",
                        kind="lvl3_reorder",
                        data=(("first_id", d1.instance_id), ("second_id", d0.instance_id)),
                    ),
                ),
            ),
        )
        rag_lvl3_reorder = retrieve_card_context(lvl3_reorder_state)
        self.assertEqual({c.card_id for c in rag_lvl3_reorder.boss_cards}, {d0.card_id, d1.card_id})
        self.assertNotIn(d2.card_id, {c.card_id for c in rag_lvl3_reorder.boss_cards})

    def test_text_keyword_patterns_inflections_and_uppercase_only(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        boss_base = replace(
            base.boss,
            exhaust_trigger=replace(base.boss.exhaust_trigger, keywords=()),
            pending_triggers=(),
            discard_pile=(),
            side_discard_pile=(),
            minions_in_play=(),
            active_level_token=None,
        )
        player_base = replace(
            base.players[0],
            hand=(),
            equipped_weapons=(),
            play_area=(),
            active_effects=(),
        )
        empty_market = replace(
            base.market_row,
            supply_decks=tuple(replace(d, cards=()) for d in base.market_row.supply_decks),
        )

        # Lowercase prose / title-case "Activate" must NOT match uppercase-only keywords.
        quiet_state = replace(
            base,
            players=(player_base,),
            market_row=empty_market,
            boss=replace(
                boss_base,
                rules=("Activate to buy 1 or more cards.",),
            ),
        )
        quiet_kws = {k.id for k in retrieve_card_context(quiet_state).keywords}
        self.assertTrue(quiet_kws.isdisjoint({"activate", "buy", "instant", "or"}))

        # Inflected attack/equip and uppercase OR/ACTIVATE/INSTANT/BUY DO match.
        rich_state = replace(
            base,
            players=(player_base,),
            market_row=empty_market,
            boss=replace(
                boss_base,
                rules=(
                    "When a minion attacks, equipping a weapon triggers INSTANT OR ACTIVATE, or BUY.",
                ),
            ),
        )
        rich_kws = {k.id for k in retrieve_card_context(rich_state).keywords}
        self.assertTrue(
            {"attack", "equip", "instant", "or", "activate", "buy"}.issubset(rich_kws)
        )

    def test_difficulty_token_and_level_token_keywords(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        nm_tok = next(t for t in base.boss.level_tokens if t.level == 4).nightmare
        nm_diff = next(d for d in base.boss.difficulty_tokens if d.difficulty == Difficulty.NIGHTMARE)

        nm_state = replace(
            base,
            difficulty=Difficulty.NIGHTMARE,
            boss=replace(base.boss, difficulty=Difficulty.NIGHTMARE, level=4, active_level_token=nm_tok),
        )
        rag_nm = retrieve_card_context(nm_state)
        self.assertEqual(rag_nm.boss_rules.difficulty_rules_text, nm_diff.rules_text)
        self.assertIn(nm_diff.rules_text, rag_nm.text)
        assert nm_tok.instant_text is not None and nm_tok.activate_text is not None
        self.assertIn(nm_tok.instant_text, rag_nm.text)
        self.assertIn(nm_tok.activate_text, rag_nm.text)
        kw_ids = {k.id for k in rag_nm.keywords}
        self.assertTrue({"instant", "activate", "power_up"}.issubset(kw_ids))

        # Normal difficulty has no difficulty token text.
        rag_normal = retrieve_card_context(base)
        self.assertIsNone(rag_normal.boss_rules.difficulty_rules_text)
        self.assertNotIn("Difficulty (", rag_normal.text)

    def test_prompt_serializer_integrates_card_context(self) -> None:
        state = _advance_to_phase(build_initial_mvp_state(rng_seed=42), TurnPhase.PLAYER_MAIN)
        prompt = serialize_decision_prompt(state)

        self.assertIsNotNone(prompt.card_context)
        assert prompt.card_context is not None
        self.assertEqual(prompt.card_context.text, retrieve_card_context(state).text)
        expected_text = (
            f"{prompt.board_snapshot}\n\n"
            f"{prompt.card_context.text}\n\n"
            f"{prompt.legal_actions_text}"
        )
        self.assertEqual(prompt.text, expected_text)

        prompt_no_rag = serialize_decision_prompt(state, include_card_context=False)
        self.assertIsNone(prompt_no_rag.card_context)
        self.assertEqual(
            prompt_no_rag.text,
            f"{prompt_no_rag.board_snapshot}\n\n{prompt_no_rag.legal_actions_text}",
        )

    def test_missing_catalog_card_raises_key_error(self) -> None:
        base = _advance_to_phase(build_initial_mvp_state(rng_seed=1), TurnPhase.PLAYER_MAIN)
        card = base.players[0].hand[0]
        # Bypass GameState.__post_init__ to simulate catalog drift.
        with self.subTest(catalog="card_catalog"):
            bad_state = replace(base, players=(replace(base.players[0], hand=(card,)),))
            object.__setattr__(
                bad_state,
                "card_catalog",
                tuple(c for c in bad_state.card_catalog if c.id != card.card_id),
            )
            with self.assertRaises(KeyError):
                retrieve_card_context(bad_state)

        with self.subTest(catalog="boss_card_catalog"):
            bcard = (base.boss.deck + base.boss.discard_pile + base.boss.side_deck)[0]
            bad_boss_state = replace(
                base,
                boss=replace(
                    base.boss,
                    deck=tuple(c for c in base.boss.deck if c.instance_id != bcard.instance_id),
                    side_deck=tuple(c for c in base.boss.side_deck if c.instance_id != bcard.instance_id),
                    discard_pile=(bcard,),
                ),
            )
            object.__setattr__(
                bad_boss_state,
                "boss_card_catalog",
                tuple(c for c in bad_boss_state.boss_card_catalog if c.id != bcard.card_id),
            )
            with self.assertRaises(KeyError):
                retrieve_card_context(bad_boss_state)

        with self.subTest(catalog="keywords"):
            kw_card = next(c for c in base.players[0].hand if c.keywords)
            missing_kw = kw_card.keywords[0]
            bad_kw_state = replace(base, players=(replace(base.players[0], hand=(kw_card,)),))
            object.__setattr__(
                bad_kw_state,
                "keywords",
                tuple(k for k in bad_kw_state.keywords if k.id != missing_kw),
            )
            with self.assertRaises(KeyError):
                retrieve_card_context(bad_kw_state)

    def test_end_to_end_full_games_cover_all_active_cards_deterministically(self) -> None:
        for seed in (0, 3, 12):
            for agent in (HeuristicAgent(), RandomAgent(seed=seed)):
                with self.subTest(seed=seed, agent=agent.name):
                    state = build_initial_mvp_state(rng_seed=seed)
                    card_defs = {c.id: c for c in state.card_catalog}
                    boss_defs = {c.id: c for c in state.boss_card_catalog}
                    steps = 0
                    while state.outcome == GameOutcome.IN_PROGRESS and steps < 500:
                        prompt = serialize_decision_prompt(state)
                        rag = prompt.card_context
                        assert rag is not None

                        # Determinism.
                        self.assertEqual(rag.text, retrieve_card_context(state).text)

                        # Uniqueness of IDs.
                        p_ids = [c.card_id for c in rag.player_cards]
                        b_ids = [c.card_id for c in rag.boss_cards]
                        k_ids = [k.id for k in rag.keywords]
                        self.assertEqual(len(p_ids), len(set(p_ids)))
                        self.assertEqual(len(b_ids), len(set(b_ids)))
                        self.assertEqual(len(k_ids), len(set(k_ids)))

                        # 100% coverage of active hand, equipped, play area, market top, minions, boss/side discard.
                        player = state.players[0]
                        for card in (*player.hand, *player.equipped_weapons, *player.play_area):
                            self.assertIn(card.card_id, p_ids)
                            self.assertIn(card_defs[card.card_id].text, prompt.text)
                        for deck in state.market_row.supply_decks:
                            if not deck.is_empty and deck.top_card is not None:
                                self.assertIn(deck.top_card.card_id, p_ids)
                                self.assertIn(card_defs[deck.top_card.card_id].text, prompt.text)
                        for m in state.boss.minions_in_play:
                            self.assertIn(m.card_id, b_ids)
                            self.assertIn(boss_defs[m.card_id].text, prompt.text)
                        for bc in (*state.boss.discard_pile, *state.boss.side_discard_pile):
                            self.assertIn(bc.card_id, b_ids)
                            self.assertIn(boss_defs[bc.card_id].text, prompt.text)

                        legal = get_legal_actions(state)
                        state = apply_action(state, agent.select_action(state, legal))
                        steps += 1


if __name__ == "__main__":
    unittest.main()
