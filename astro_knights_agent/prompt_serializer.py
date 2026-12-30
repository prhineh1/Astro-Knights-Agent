"""Deterministic, compact decision-prompt serializer and trivial-choice pruning.

Formats an in-progress ``astro_knights_engine.GameState`` into a compact LLM
decision prompt while:
- Preserving exact ordered discard-pile history (including the player discard
  pile in bottom-to-top / next-drawn order for the no-shuffle deck flip, plus
  boss, droid side-deck, and turn-order discard piles).
- Summarizing boss, active level token, minions/droids vs. loss threshold,
  homeworld, player, equipped weapons, hand, play area, market row (all supply
  decks with top card metadata, remaining count, and overcharge availability),
  and turn-order pool state.
- Pruning strictly equivalent duplicate legal actions while preserving every
  distinct card-order choice and maintaining a deterministic bidirectional
  mapping between prompt numbers (``1..N``) and engine ``Action.action_id``
  values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from astro_knights_engine import (
    Action,
    BossCardDef,
    BossCardInstance,
    BossCardType,
    BossPhase,
    CardDef,
    CardInstance,
    GameOutcome,
    GameState,
    MinionInstance,
    PendingOption,
    TurnOrderCard,
    TurnPhase,
    get_legal_actions,
)

from .card_rag import CardRagContext, retrieve_card_context

_MINION_TARGET_OPT_KINDS = frozenset({
    "deal_damage_target",
    "deal_divided_one",
    "deal_damage_minion_target",
    "defeat_minion",
    "discard_droid_in_play",
})


@dataclass(frozen=True, slots=True)
class NumberedAction:
    """One entry in the pruned numbered legal action list presented to the LLM."""

    number: int
    action: Action
    label: str
    equivalent_action_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PruneResult:
    """Result of pruning strictly equivalent legal actions."""

    kept: tuple[NumberedAction, ...]
    pruned_actions: tuple[Action, ...]
    number_to_action_id: dict[int, str]
    action_id_to_number: dict[str, int]


@dataclass(frozen=True, slots=True)
class DecisionPrompt:
    """Serialized deterministic decision prompt and bidirectional action map."""

    text: str
    board_snapshot: str
    legal_actions_text: str
    actions: tuple[NumberedAction, ...]
    pruned_actions: tuple[Action, ...]
    number_to_action_id: dict[int, str]
    action_id_to_number: dict[str, int]
    turn_number: int
    phase: TurnPhase
    pending_kind: str | None = None
    raw_legal_action_count: int = 0
    card_context: CardRagContext | None = None

    def action_id_for_number(self, number: int) -> str:
        """Return the engine ``action_id`` mapped to prompt choice ``number``."""
        return self.number_to_action_id[number]

    def number_for_action_id(self, action_id: str) -> int:
        """Return the prompt choice number mapped to engine ``action_id``."""
        return self.action_id_to_number[action_id]


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


def _card_defs(state: GameState) -> dict[str, CardDef]:
    return {c.id: c for c in state.card_catalog}


def _boss_card_defs(state: GameState) -> dict[str, BossCardDef]:
    return {c.id: c for c in state.boss_card_catalog}


def _card_name(card: CardInstance, card_defs: dict[str, CardDef]) -> str:
    cdef = card_defs.get(card.card_id)
    return cdef.name if cdef is not None else card.card_id


def _boss_card_name(card: BossCardInstance, boss_defs: dict[str, BossCardDef]) -> str:
    bcdef = boss_defs.get(card.card_id)
    return bcdef.name if bcdef is not None else card.card_id


def _format_card_brief(card: CardInstance, card_defs: dict[str, CardDef]) -> str:
    name = _card_name(card, card_defs)
    if card.keywords:
        tags = ", ".join(card.keywords)
        return f"{name} ({card.card_type.value}, cost {card.cost}, [{tags}])"
    return f"{name} ({card.card_type.value}, cost {card.cost})"


def _format_card_names_ordered(
    cards: Sequence[CardInstance],
    card_defs: dict[str, CardDef],
    *,
    max_items: int | None = None,
    keep_head: bool = False,
) -> str:
    if not cards:
        return "(empty)"
    total = len(cards)
    if max_items is None or total <= max_items:
        return ", ".join(_card_name(c, card_defs) for c in cards)
    if keep_head:
        shown = cards[:max_items]
        omitted = total - max_items
        return ", ".join(_card_name(c, card_defs) for c in shown) + f", ... (+{omitted} newer on top)"
    omitted = total - max_items
    shown = cards[-max_items:]
    return f"(+{omitted} older below) ..., " + ", ".join(_card_name(c, card_defs) for c in shown)


def _format_boss_card_names_ordered(
    cards: Sequence[BossCardInstance],
    boss_defs: dict[str, BossCardDef],
    *,
    max_items: int | None = None,
) -> str:
    if not cards:
        return "(empty)"
    total = len(cards)
    if max_items is None or total <= max_items:
        return ", ".join(_boss_card_name(c, boss_defs) for c in cards)
    omitted = total - max_items
    shown = cards[-max_items:]
    return f"(+{omitted} older below) ..., " + ", ".join(_boss_card_name(c, boss_defs) for c in shown)


def _format_turn_order_labels_ordered(
    cards: Sequence[TurnOrderCard],
    *,
    max_items: int | None = None,
) -> str:
    if not cards:
        return "(empty)"
    labels = [c.label for c in cards]
    total = len(labels)
    if max_items is None or total <= max_items:
        return ", ".join(labels)
    omitted = total - max_items
    shown = labels[-max_items:]
    return f"(+{omitted} older below) ..., " + ", ".join(shown)


def _player_zone_index(
    state: GameState,
) -> dict[str, tuple[str, int, CardInstance]]:
    """Map player card ``instance_id`` to ``(zone_name, index, card)``."""
    player = state.players[0]
    index: dict[str, tuple[str, int, CardInstance]] = {}
    for zone_name in ("hand", "play_area", "equipped_weapons", "discard_pile", "deck"):
        for idx, card in enumerate(getattr(player, zone_name)):
            index[card.instance_id] = (zone_name, idx, card)
    return index


def _minion_index(state: GameState) -> dict[str, MinionInstance]:
    return {m.instance_id: m for m in state.boss.minions_in_play}


def _minion_activation_status(minion: MinionInstance, state: GameState) -> str:
    """Return effective per-turn activation status, ignoring stale Boss-turn flags on Player turns."""
    if state.boss.active_phase == BossPhase.INACTIVE:
        return "ready"
    if minion.has_activated_this_turn:
        return "activated"
    if minion.entered_play_turn == state.turn_number:
        return "summoned this turn"
    return "ready"


def _minion_equivalence_key(
    minion: MinionInstance,
    state: GameState,
) -> tuple[object, ...]:
    """Return a key under which two minions are gameplay-indistinguishable."""
    base: tuple[object, ...] = (
        minion.card_id,
        minion.current_health,
        minion.max_health,
    )
    if state.boss.active_phase != BossPhase.INACTIVE:
        return (*base, _minion_activation_status(minion, state))
    return base


# ---------------------------------------------------------------------------
# Trivial-choice pruning
# ---------------------------------------------------------------------------


def _pending_option_equivalence_key(
    state: GameState,
    pending_kind: str,
    opt: PendingOption,
    zone_index: dict[str, tuple[str, int, CardInstance]],
    minions: dict[str, MinionInstance],
) -> tuple[object, ...] | None:
    """Return an equivalence key for a ``PendingOption``, or ``None`` to always keep."""
    data = opt.data_dict()

    # Never prune options that target a card in the player's discard pile:
    # distinct positions produce different future draws under the no-shuffle rule.
    if opt.kind in ("destroy_discard_card", "return_weapon_to_hand", "mag_field_to_deck_top"):
        return None
    if pending_kind == "mag_field_place_weapon":
        return None

    # Level 3 Droid reveal picks: two revealed copies with the same card_id
    # place an identical Droid into play and leave the same remaining multiset
    # of card_ids to be explicitly ordered (or the same single card on top).
    if opt.kind == "lvl3_pick_droid":
        pick_id = data.get("pick_id")
        if isinstance(pick_id, str):
            side_map = {c.instance_id: c for c in state.boss.side_deck}
            card = side_map.get(pick_id)
            if card is not None:
                return ("lvl3_pick_droid", pending_kind, card.card_id)
        return None

    # Only collapse reorder options when both cards share the exact same card_id.
    if opt.kind == "boss_reorder":
        if len(state.boss.deck) >= 2 and state.boss.deck[0].card_id == state.boss.deck[1].card_id:
            return ("boss_reorder_identical", state.boss.deck[0].card_id)
        return None
    if opt.kind == "lvl3_reorder":
        first_id = str(data.get("first_id", ""))
        second_id = str(data.get("second_id", ""))
        side_map = {c.instance_id: c for c in state.boss.side_deck}
        c0 = side_map.get(first_id)
        c1 = side_map.get(second_id)
        if c0 is not None and c1 is not None and c0.card_id == c1.card_id:
            return ("lvl3_reorder_identical", c0.card_id)
        return None

    # Minion / Droid targeting options.
    if opt.kind in _MINION_TARGET_OPT_KINDS:
        if data.get("target") == "boss":
            return ("pending_boss_target", pending_kind, opt.kind, bool(data.get("peacekeeper", False)))
        inst_id = data.get("instance_id")
        if isinstance(inst_id, str) and inst_id in minions:
            m = minions[inst_id]
            return (
                "pending_minion",
                pending_kind,
                opt.kind,
                bool(data.get("peacekeeper", False)),
                _minion_equivalence_key(m, state),
            )
        return None

    # Player-zone card targeting options (hand, play_area, equipped_weapons only).
    if opt.kind in (
        "choose_attack_weapon",
        "discard_equipped_weapon",
        "discard_hand_card",
        "destroy_hand_card",
        "discard_to_power_up",
        "equip_weapon_from_hand",
        "return_fuel_to_hand",
    ):
        inst_id = data.get("instance_id")
        if isinstance(inst_id, str) and inst_id in zone_index:
            zone_name, _idx, card = zone_index[inst_id]
            if zone_name == "discard_pile":
                return None
            return ("pending_card", pending_kind, opt.kind, zone_name, card.card_id)
        return None

    # Exact duplicate fallback for options without instance-level positional data.
    # Engine dispatch (_apply_pending_option) inspects only (option.kind, option.data).
    if not any(k in data for k in ("instance_id", "pick_id", "first_id", "second_id")):
        return ("pending_exact", pending_kind, opt.kind, opt.data)
    return None


def _action_equivalence_key(
    state: GameState,
    action: Action,
    pending_options: dict[str, PendingOption],
    zone_index: dict[str, tuple[str, int, CardInstance]],
    minions: dict[str, MinionInstance],
) -> tuple[object, ...] | None:
    if state.pending_resolution is not None:
        opt = pending_options.get(action.action_id)
        if opt is None:
            return None
        return _pending_option_equivalence_key(
            state,
            state.pending_resolution.kind,
            opt,
            zone_index,
            minions,
        )

    aid = action.action_id
    for prefix in ("play_card:", "equip_weapon:", "attack_weapon:", "discard_played:", "discard_hand:"):
        if aid.startswith(prefix):
            inst_id = aid.split(":", 1)[1]
            info = zone_index.get(inst_id)
            if info is None:
                return None
            zone_name, _idx, card = info
            if zone_name == "discard_pile":
                return None
            return ("phase_card", state.phase.value, action.kind, zone_name, card.card_id)

    return ("phase_exact", state.phase.value, action.kind, aid)


def _enrich_action_label(
    state: GameState,
    action: Action,
    pending_options: dict[str, PendingOption],
    zone_index: dict[str, tuple[str, int, CardInstance]],
    minions: dict[str, MinionInstance],
    group_size: int,
) -> str:
    label = action.label
    opt = pending_options.get(action.action_id) if state.pending_resolution is not None else None
    if opt is not None:
        # Annotate discard-pile position so identical card names remain distinguishable
        # under the no-shuffle rule (position 1 = bottom = next drawn on deck flip).
        if opt.kind in ("destroy_discard_card", "return_weapon_to_hand"):
            inst_id = opt.data_dict().get("instance_id")
            if isinstance(inst_id, str) and inst_id in zone_index:
                zone_name, idx, _card = zone_index[inst_id]
                if zone_name == "discard_pile":
                    total = len(state.players[0].discard_pile)
                    pos = idx + 1
                    pos_note = f"discard pos {pos}/{total}, next drawn" if idx == 0 else f"discard pos {pos}/{total}"
                    label = f"{label} [{pos_note}]"
        # Annotate minion activation state during Boss turns so unpruned minions
        # with identical name/HP remain distinguishable.
        elif opt.kind in _MINION_TARGET_OPT_KINDS and state.boss.active_phase != BossPhase.INACTIVE:
            inst_id = opt.data_dict().get("instance_id")
            if isinstance(inst_id, str) and inst_id in minions:
                act_state = _minion_activation_status(minions[inst_id], state)
                label = f"{label} [{act_state}]"

    if group_size > 1:
        if opt is not None and opt.kind in _MINION_TARGET_OPT_KINDS:
            label = f"{label} ({group_size} identical targets)"
        elif opt is not None and opt.kind in ("boss_reorder", "lvl3_reorder"):
            label = f"{label} (identical cards)"
        else:
            label = f"{label} ({group_size} identical copies)"
    return label


def prune_legal_actions(
    state: GameState,
    legal_actions: Sequence[Action],
) -> PruneResult:
    """Prune strictly equivalent legal actions and build a 1..N bijection.

    Preserves distinct card-order choices whenever discard ordering affects
    future draws. Within each equivalence group, selects the lexicographically
    smallest ``action_id`` as the canonical representative for determinism.
    """
    seen_ids: set[str] = set()
    for action in legal_actions:
        if action.action_id in seen_ids:
            raise ValueError(f"Duplicate action_id in legal_actions: {action.action_id!r}")
        seen_ids.add(action.action_id)

    zone_index = _player_zone_index(state)
    minions = _minion_index(state)
    pending_options = (
        {opt.option_id: opt for opt in state.pending_resolution.options}
        if state.pending_resolution is not None
        else {}
    )

    groups: list[list[Action]] = []
    key_to_group_idx: dict[tuple[object, ...], int] = {}

    for action in legal_actions:
        key = _action_equivalence_key(state, action, pending_options, zone_index, minions)
        if key is None:
            groups.append([action])
            continue
        group_idx = key_to_group_idx.get(key)
        if group_idx is None:
            key_to_group_idx[key] = len(groups)
            groups.append([action])
        else:
            groups[group_idx].append(action)

    kept: list[NumberedAction] = []
    pruned: list[Action] = []
    number_to_action_id: dict[int, str] = {}
    action_id_to_number: dict[str, int] = {}

    for number, group in enumerate(groups, start=1):
        ordered_group = sorted(group, key=lambda a: a.action_id)
        rep = ordered_group[0]
        pruned.extend(ordered_group[1:])
        label = _enrich_action_label(state, rep, pending_options, zone_index, minions, len(ordered_group))
        eq_ids = tuple(a.action_id for a in ordered_group)
        kept.append(
            NumberedAction(
                number=number,
                action=rep,
                label=label,
                equivalent_action_ids=eq_ids,
            )
        )
        number_to_action_id[number] = rep.action_id
        action_id_to_number[rep.action_id] = number

    return PruneResult(
        kept=tuple(kept),
        pruned_actions=tuple(pruned),
        number_to_action_id=number_to_action_id,
        action_id_to_number=action_id_to_number,
    )


# ---------------------------------------------------------------------------
# Compact board-state serializer
# ---------------------------------------------------------------------------


def serialize_board_state(
    state: GameState,
    *,
    max_discard_cards: int | None = None,
) -> str:
    """Serialize ``state`` into a compact, deterministic text snapshot.

    All discard piles (player, boss, droid side deck, and turn-order pool) are
    rendered as explicit ordered card lists in bottom-to-top order—never as
    count-only summaries. For the player discard pile under the no-shuffle rule,
    bottom-to-top equals next-drawn-first order on deck flip.
    """
    if max_discard_cards is not None and max_discard_cards < 1:
        raise ValueError(f"max_discard_cards must be >= 1 or None, got {max_discard_cards}")

    card_defs = _card_defs(state)
    boss_defs = _boss_card_defs(state)
    boss = state.boss
    hw = state.homeworld
    player = state.players[0]
    pool = state.turn_order_pool

    lines: list[str] = []

    # Turn / phase header
    active_player = state.active_player_id if state.active_player_id is not None else "none"
    lines.append(
        f"Turn {state.turn_number} | Phase: {state.phase.value} | "
        f"Active: {active_player} | Mode: {state.mode.value} ({state.difficulty.value})"
    )

    # Pending resolution context (when present)
    if state.pending_resolution is not None:
        res = state.pending_resolution
        lines.append(
            f"Pending [{res.kind}] (source: {res.source_id}, return: {res.return_phase.value}): "
            f"{res.prompt}"
        )
        if res.continuation:
            queued = ", ".join(eff.kind for eff in res.continuation)
            lines.append(f"  Queued after: {queued}")

    # Boss snapshot
    hp_str = f"{boss.health}/{boss.max_health}" if boss.max_health is not None else str(boss.health)
    lines.append(
        f"Boss: {boss.name} | HP: {hp_str} | Level: {boss.level}/{boss.max_level} | "
        f"Boss Phase: {boss.active_phase.value}"
    )
    if boss.active_level_token is not None:
        tok = boss.active_level_token
        tok_parts = [f"minion +{tok.minion_bonus_health} HP"]
        if tok.instant_text is not None:
            tok_parts.append(f"Instant: {tok.instant_text}")
        if tok.activate_text is not None:
            tok_parts.append(f"Activate: {tok.activate_text}")
        lines.append(
            f"  Active Level Token (L{tok.level}, {tok.side}): " + " | ".join(tok_parts)
        )
    else:
        lines.append("  Active Level Token: none (level 1)")

    droid_count = sum(1 for m in boss.minions_in_play if m.card_type == BossCardType.MINION_DROID)
    if boss.minion_loss_threshold is not None:
        droid_header = f"Droids: {droid_count}/{boss.minion_loss_threshold}"
    else:
        droid_header = f"Droids: {droid_count}"
    if boss.minions_in_play:
        minion_strs = []
        for m in boss.minions_in_play:
            kind_tag = "Droid" if m.card_type == BossCardType.MINION_DROID else "Minion"
            act_state = _minion_activation_status(m, state)
            kw = f", [{', '.join(m.keywords)}]" if m.keywords else ""
            minion_strs.append(
                f"{m.name} ({kind_tag}, {m.current_health}/{m.max_health} HP, {act_state}{kw})"
            )
        lines.append(
            f"  Minions in Play ({len(boss.minions_in_play)}; {droid_header}): "
            + "; ".join(minion_strs)
        )
    else:
        lines.append(f"  Minions in Play (0; {droid_header}): none")

    boss_discard_str = _format_boss_card_names_ordered(
        boss.discard_pile, boss_defs, max_items=max_discard_cards
    )
    boss_destroyed_suffix = f" | Destroyed: {len(boss.destroyed_pile)}" if boss.destroyed_pile else ""
    lines.append(
        f"  Boss Deck: {len(boss.deck)} remaining | "
        f"Boss Discard (bottom->top, {len(boss.discard_pile)}): {boss_discard_str}"
        f"{boss_destroyed_suffix}"
    )
    if boss.side_deck_id is not None or boss.side_deck or boss.side_discard_pile:
        side_label = boss.side_deck_id or "side"
        side_discard_str = _format_boss_card_names_ordered(
            boss.side_discard_pile, boss_defs, max_items=max_discard_cards
        )
        lines.append(
            f"  Droid Side Deck ({side_label}): {len(boss.side_deck)} remaining | "
            f"Droid Discard (bottom->top, {len(boss.side_discard_pile)}): {side_discard_str}"
        )
    if boss.pending_triggers:
        trig_strs = [f"{t.timing.value}:{t.source_id}" for t in boss.pending_triggers if not t.resolved]
        if trig_strs:
            lines.append("  Pending Boss Triggers: " + ", ".join(trig_strs))

    # Homeworld snapshot
    lines.append(
        f"Homeworld: {hw.name} | HP: {hw.health}/{hw.max_health} | "
        f"Power: {hw.power}/{hw.max_power}"
    )

    # Player snapshot
    status = "EXHAUSTED" if player.is_exhausted else "active"
    lines.append(
        f"Player: {player.name} | HP: {player.health}/{player.max_health} | Status: {status} | "
        f"Slots: {len(player.equipped_weapons)}/{player.slots} used (max {player.max_slots}, "
        f"+1={player.slot_gain_cost_energy}E) | "
        f"Power: {player.power}/{player.max_power} (+1={player.power_gain_cost_energy}E) | "
        f"Energy: {player.energy}"
    )
    if player.active_effects:
        eff_strs = []
        for eff in player.active_effects:
            if eff.remaining_uses is not None:
                unit = "use" if eff.remaining_uses == 1 else "uses"
                uses = f" ({eff.remaining_uses} {unit} left)"
            else:
                uses = ""
            eff_strs.append(f"{eff.description}{uses}")
        lines.append("  Active Effects: " + "; ".join(eff_strs))
    else:
        lines.append("  Active Effects: none")

    if player.equipped_weapons:
        eq_str = ", ".join(_format_card_brief(c, card_defs) for c in player.equipped_weapons)
    else:
        eq_str = "(none)"
    lines.append(f"  Equipped Weapons ({len(player.equipped_weapons)}): {eq_str}")

    if player.hand:
        hand_str = ", ".join(_format_card_brief(c, card_defs) for c in player.hand)
    else:
        hand_str = "(empty)"
    lines.append(f"  Hand ({len(player.hand)}): {hand_str}")

    if player.play_area:
        play_str = ", ".join(_format_card_brief(c, card_defs) for c in player.play_area)
    else:
        play_str = "(empty)"
    lines.append(f"  Play Area ({len(player.play_area)}): {play_str}")

    player_discard_str = _format_card_names_ordered(
        player.discard_pile,
        card_defs,
        max_items=max_discard_cards,
        keep_head=True,
    )
    lines.append(
        f"  Player Deck: {len(player.deck)} remaining | "
        f"Player Discard (bottom->top, next drawn first, {len(player.discard_pile)}): "
        f"{player_discard_str}"
    )

    # Market row (all supply decks)
    destroyed_supply = (
        f" (destroyed: {len(state.market_row.destroyed_supply_cards)})"
        if state.market_row.destroyed_supply_cards
        else ""
    )
    lines.append(f"Market Row ({len(state.market_row.supply_decks)} supply decks){destroyed_supply}:")
    for deck in state.market_row.supply_decks:
        if deck.is_empty or deck.top_card is None:
            lines.append(f"  - {deck.deck_id.value}: EMPTY | 0 left | overcharge: n/a")
            continue
        oc = "overcharge: yes" if deck.overcharge_enabled else "overcharge: no"
        top = deck.top_card
        brief = _format_card_brief(top, card_defs)
        lines.append(f"  - {deck.deck_id.value}: {brief} | {len(deck.cards)} left | {oc}")

    # Turn-order pool
    active_to = pool.active_card.label if pool.active_card is not None else "none"
    to_discard_str = _format_turn_order_labels_ordered(
        pool.discard_pile, max_items=max_discard_cards
    )
    lines.append(
        f"Turn-Order Pool: Active={active_to} | Deck: {len(pool.deck)} remaining | "
        f"Discard (bottom->top, {len(pool.discard_pile)}): {to_discard_str}"
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Full decision prompt builder
# ---------------------------------------------------------------------------


def serialize_decision_prompt(
    state: GameState,
    legal_actions: Sequence[Action] | None = None,
    *,
    max_discard_cards: int | None = None,
    include_card_context: bool = True,
) -> DecisionPrompt:
    """Build a deterministic compact prompt and pruned action mapping for ``state``.

    When ``include_card_context`` is True (the default), injects the minimal
    verbatim card-text and keyword RAG reference section produced by
    ``retrieve_card_context(state)`` between the board snapshot and the legal
    action list.

    Raises ``ValueError`` if ``state`` is terminal or has no legal actions.
    """
    if state.outcome != GameOutcome.IN_PROGRESS or state.phase == TurnPhase.GAME_OVER:
        raise ValueError(
            f"Cannot serialize decision prompt for terminal state "
            f"(phase={state.phase.value!r}, outcome={state.outcome.value!r})"
        )

    actions_list = list(get_legal_actions(state)) if legal_actions is None else list(legal_actions)
    if not actions_list:
        raise ValueError(
            f"Cannot serialize decision prompt with no legal actions at phase={state.phase.value!r}"
        )

    board_snapshot = serialize_board_state(state, max_discard_cards=max_discard_cards)
    card_context = retrieve_card_context(state) if include_card_context else None
    pruned = prune_legal_actions(state, actions_list)

    action_lines = [f"Legal Actions (choose 1..{len(pruned.kept)}):"]
    for item in pruned.kept:
        action_lines.append(f"  {item.number}. {item.label}")
    legal_actions_text = "\n".join(action_lines)

    sections = [board_snapshot]
    if card_context is not None:
        sections.append(card_context.text)
    sections.append(legal_actions_text)
    text = "\n\n".join(sections)
    return DecisionPrompt(
        text=text,
        board_snapshot=board_snapshot,
        legal_actions_text=legal_actions_text,
        actions=pruned.kept,
        pruned_actions=pruned.pruned_actions,
        number_to_action_id=pruned.number_to_action_id,
        action_id_to_number=pruned.action_id_to_number,
        turn_number=state.turn_number,
        phase=state.phase,
        pending_kind=(
            state.pending_resolution.kind if state.pending_resolution is not None else None
        ),
        raw_legal_action_count=len(actions_list),
        card_context=card_context,
    )
