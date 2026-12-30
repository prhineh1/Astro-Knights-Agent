"""Deterministic minimal card-text RAG context injector.

Retrieves and deduplicates verbatim rules text, metadata, and keyword
definitions directly from ``GameState.card_catalog``,
``GameState.boss_card_catalog``, ``GameState.keywords``, hero/homeworld
abilities, and active boss rules/tokens so the LLM never relies on memorized
or hallucinated card effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from astro_knights_engine import (
    BossCardDef,
    BossTrigger,
    CardDef,
    GameState,
    KeywordDef,
    LevelTokenSide,
)

_OPTION_INSTANCE_KEYS: tuple[str, ...] = (
    "instance_id",
    "pick_id",
    "first_id",
    "second_id",
)

# Unambiguous phrase patterns used ONLY for structured rules text that does not
# carry its own ``.keywords`` tuple (hero/homeworld abilities, boss rules,
# difficulty tokens, and active level token text). ``activate``, ``buy``,
# ``instant``, and ``or`` match uppercase only to avoid false positives on
# lowercase prose (e.g. "or more") and title-case player ability phrasing
# (e.g. "Activate during your main phase").
_TEXT_KEYWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("activate", re.compile(r"\bACTIVATE\b")),
    ("ally", re.compile(r"\ball(?:y|ies)\b", re.IGNORECASE)),
    ("attack", re.compile(r"\battack(?:s|ed|ing)?\b", re.IGNORECASE)),
    ("buy", re.compile(r"\bBUY\b")),
    ("destroy", re.compile(r"\bdestroy(?:s|ed|ing)?\b", re.IGNORECASE)),
    ("energy", re.compile(r"\{energy\}|\benergy\b", re.IGNORECASE)),
    ("equip", re.compile(r"\bequip(?:s|ped|ping)?\b", re.IGNORECASE)),
    ("exhausted", re.compile(r"\bexhaust(?:s|ed|ing|ion)?\b", re.IGNORECASE)),
    ("instant", re.compile(r"\bINSTANT\b")),
    ("or", re.compile(r"\bOR\b")),
    ("overcharge", re.compile(r"\bovercharge\b", re.IGNORECASE)),
    ("power_up", re.compile(r"\bpowers?\s+(?:up|down)\b|\bfull\s+power\b", re.IGNORECASE)),
    ("slot", re.compile(r"\bslots?\b", re.IGNORECASE)),
)


@dataclass(frozen=True, slots=True)
class CardTextEntry:
    """Verbatim player/supply card entry from ``GameState.card_catalog``."""

    card_id: str
    name: str
    card_type: str
    cost: int
    set_id: str
    keywords: tuple[str, ...]
    text: str


@dataclass(frozen=True, slots=True)
class BossCardTextEntry:
    """Verbatim boss card entry from ``GameState.boss_card_catalog``."""

    card_id: str
    name: str
    card_type: str
    health: int | None
    set_id: str
    keywords: tuple[str, ...]
    text: str


@dataclass(frozen=True, slots=True)
class AbilityTextEntry:
    """Verbatim hero or homeworld full-power ability entry."""

    owner_kind: str
    owner_id: str
    name: str
    set_id: str
    timing: str
    cost: str
    text: str


@dataclass(frozen=True, slots=True)
class BossRulesContext:
    """Active boss rules, level token, exhaust trigger, and pending triggers."""

    boss_id: str
    name: str
    set_id: str
    difficulty: str
    rules: tuple[str, ...]
    difficulty_rules_text: str | None
    active_level_token: LevelTokenSide | None
    exhaust_trigger: BossTrigger
    pending_triggers: tuple[BossTrigger, ...]


@dataclass(frozen=True, slots=True)
class KeywordEntry:
    """Verbatim keyword definition from ``GameState.keywords``."""

    id: str
    name: str
    set_id: str
    description: str


@dataclass(frozen=True, slots=True)
class CardRagContext:
    """Deduplicated verbatim rules/card-text context for a decision point."""

    player_cards: tuple[CardTextEntry, ...]
    boss_cards: tuple[BossCardTextEntry, ...]
    abilities: tuple[AbilityTextEntry, ...]
    boss_rules: BossRulesContext
    keywords: tuple[KeywordEntry, ...]
    text: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _keywords_from_text(text: str, valid_kw_ids: set[str]) -> set[str]:
    found: set[str] = set()
    for kw_id, pattern in _TEXT_KEYWORD_PATTERNS:
        if kw_id in valid_kw_ids and pattern.search(text):
            found.add(kw_id)
    return found


def _format_verbatim_field(header: str, verbatim_text: str) -> str:
    """Attach ``verbatim_text`` untouched so exact substring fidelity holds."""
    if "\n" in verbatim_text:
        return f"{header}:\n{verbatim_text}"
    return f"{header}: {verbatim_text}"


def _build_instance_lookups(
    state: GameState,
) -> tuple[dict[str, str], dict[str, str]]:
    """Map card/minion ``instance_id`` to ``card_id`` for player and boss cards."""
    player_instances: dict[str, str] = {}
    player = state.players[0]
    for zone in (
        player.hand,
        player.play_area,
        player.equipped_weapons,
        player.discard_pile,
        player.deck,
    ):
        for card in zone:
            player_instances[card.instance_id] = card.card_id
    for supply_deck in state.market_row.supply_decks:
        for card in supply_deck.cards:
            player_instances[card.instance_id] = card.card_id

    boss_instances: dict[str, str] = {}
    boss = state.boss
    for minion in boss.minions_in_play:
        boss_instances[minion.instance_id] = minion.card_id
    for boss_zone in (
        boss.deck,
        boss.discard_pile,
        boss.side_deck,
        boss.side_discard_pile,
        boss.destroyed_pile,
    ):
        for bcard in boss_zone:
            boss_instances[bcard.instance_id] = bcard.card_id

    return player_instances, boss_instances


def _collect_active_card_ids(
    state: GameState,
    card_defs: dict[str, CardDef],
    boss_defs: dict[str, BossCardDef],
) -> tuple[set[str], set[str], set[str]]:
    """Collect deduplicated active player card IDs, boss card IDs, and instance keywords."""
    player_card_ids: set[str] = set()
    boss_card_ids: set[str] = set()
    extra_keywords: set[str] = set()

    player = state.players[0]
    boss = state.boss

    # Player active zones: hand, equipped weapon slots, play area.
    for zone in (player.hand, player.equipped_weapons, player.play_area):
        for card in zone:
            player_card_ids.add(card.card_id)
            extra_keywords.update(card.keywords)

    # Market row: visible top card of every non-empty supply deck.
    for supply_deck in state.market_row.supply_decks:
        if not supply_deck.is_empty and supply_deck.top_card is not None:
            top = supply_deck.top_card
            player_card_ids.add(top.card_id)
            extra_keywords.update(top.keywords)

    # Active player turn effects (when sourced from a known card).
    for effect in player.active_effects:
        if effect.source_card_id in card_defs:
            player_card_ids.add(effect.source_card_id)
        elif effect.source_card_id in boss_defs:
            boss_card_ids.add(effect.source_card_id)

    # Active boss zones: minions in play, visible boss discard, visible side discard.
    for minion in boss.minions_in_play:
        boss_card_ids.add(minion.card_id)
        extra_keywords.update(minion.keywords)
    for bcard in boss.discard_pile:
        boss_card_ids.add(bcard.card_id)
        extra_keywords.update(bcard.keywords)
    for scard in boss.side_discard_pile:
        boss_card_ids.add(scard.card_id)
        extra_keywords.update(scard.keywords)

    # Unresolved pending boss triggers sourced from a boss card.
    for trig in boss.pending_triggers:
        if not trig.resolved and trig.source_id in boss_defs:
            boss_card_ids.add(trig.source_id)

    # Pending resolution: source card, continuation sources, option-referenced
    # cards (including discard/supply/side-deck targets), and revealed boss top two.
    if state.pending_resolution is not None:
        res = state.pending_resolution
        if res.source_id in card_defs:
            player_card_ids.add(res.source_id)
        elif res.source_id in boss_defs:
            boss_card_ids.add(res.source_id)

        for cont in res.continuation:
            if cont.source_id in card_defs:
                player_card_ids.add(cont.source_id)
            elif cont.source_id in boss_defs:
                boss_card_ids.add(cont.source_id)

        player_instances, boss_instances = _build_instance_lookups(state)
        reveals_boss_top_two = res.kind == "reorder_boss_top_two"

        for opt in res.options:
            if opt.kind == "boss_reorder":
                reveals_boss_top_two = True
            data = opt.data_dict()
            candidate_ids: list[str] = []
            for key in _OPTION_INSTANCE_KEYS:
                val = data.get(key)
                if isinstance(val, str) and val:
                    candidate_ids.append(val)
            revealed = data.get("revealed_ids")
            if isinstance(revealed, str) and revealed:
                for raw_id in revealed.split(","):
                    stripped = raw_id.strip()
                    if stripped:
                        candidate_ids.append(stripped)

            for inst_id in candidate_ids:
                if inst_id in player_instances:
                    player_card_ids.add(player_instances[inst_id])
                elif inst_id in boss_instances:
                    boss_card_ids.add(boss_instances[inst_id])

        if reveals_boss_top_two:
            for bcard in boss.deck[:2]:
                boss_card_ids.add(bcard.card_id)
                extra_keywords.update(bcard.keywords)

    return player_card_ids, boss_card_ids, extra_keywords


def _format_card_context(
    player_cards: tuple[CardTextEntry, ...],
    boss_cards: tuple[BossCardTextEntry, ...],
    abilities: tuple[AbilityTextEntry, ...],
    boss_rules: BossRulesContext,
    keywords: tuple[KeywordEntry, ...],
) -> str:
    lines: list[str] = ["Card & Rules Reference (verbatim from GameState catalogs):"]

    lines.append("Abilities:")
    for ab in abilities:
        kind_label = "Hero" if ab.owner_kind == "hero" else "Homeworld"
        header = (
            f"  - {kind_label}: {ab.name} "
            f"[id={ab.owner_id}, set={ab.set_id}, timing={ab.timing}, cost={ab.cost}]"
        )
        lines.append(_format_verbatim_field(header, ab.text))

    lines.append(
        f"Boss Rules ({boss_rules.name}, id={boss_rules.boss_id}, "
        f"set={boss_rules.set_id}, difficulty={boss_rules.difficulty}):"
    )
    for rule_text in boss_rules.rules:
        lines.append(_format_verbatim_field("  - Rule", rule_text))
    if boss_rules.difficulty_rules_text is not None:
        lines.append(
            _format_verbatim_field(
                f"  - Difficulty ({boss_rules.difficulty})",
                boss_rules.difficulty_rules_text,
            )
        )
    if boss_rules.active_level_token is not None:
        tok = boss_rules.active_level_token
        parts: list[str] = [f"minion +{tok.minion_bonus_health} HP"]
        if tok.instant_text is not None:
            parts.append(f"Instant: {tok.instant_text}")
        if tok.activate_text is not None:
            parts.append(f"Activate: {tok.activate_text}")
        lines.append(
            f"  - Active Level Token (L{tok.level}, {tok.side}): " + " | ".join(parts)
        )
    else:
        lines.append("  - Active Level Token: none (level 1)")

    ex = boss_rules.exhaust_trigger
    ex_kw = ", ".join(ex.keywords) if ex.keywords else "none"
    lines.append(
        _format_verbatim_field(f"  - Exhaust Trigger [keywords: {ex_kw}]", ex.text)
    )
    for trig in boss_rules.pending_triggers:
        trig_kw = ", ".join(trig.keywords) if trig.keywords else "none"
        lines.append(
            _format_verbatim_field(
                f"  - Pending Trigger ({trig.timing.value}, source={trig.source_id}, keywords: {trig_kw})",
                trig.text,
            )
        )

    lines.append(f"Cards ({len(player_cards)} unique):")
    if player_cards:
        for entry in player_cards:
            kw_str = ", ".join(entry.keywords) if entry.keywords else "none"
            header = (
                f"  - {entry.name} "
                f"[id={entry.card_id}, type={entry.card_type}, cost={entry.cost}, "
                f"set={entry.set_id}, keywords: {kw_str}]"
            )
            lines.append(_format_verbatim_field(header, entry.text))
    else:
        lines.append("  - none")

    lines.append(f"Boss Cards ({len(boss_cards)} unique):")
    if boss_cards:
        for bentry in boss_cards:
            hp_str = str(bentry.health) if bentry.health is not None else "-"
            kw_str = ", ".join(bentry.keywords) if bentry.keywords else "none"
            header = (
                f"  - {bentry.name} "
                f"[id={bentry.card_id}, type={bentry.card_type}, hp={hp_str}, "
                f"set={bentry.set_id}, keywords: {kw_str}]"
            )
            lines.append(_format_verbatim_field(header, bentry.text))
    else:
        lines.append("  - none")

    lines.append(f"Keywords ({len(keywords)} unique):")
    if keywords:
        for kw in keywords:
            header = f"  - {kw.name} [id={kw.id}, set={kw.set_id}]"
            lines.append(_format_verbatim_field(header, kw.description))
    else:
        lines.append("  - none")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def retrieve_card_context(state: GameState) -> CardRagContext:
    """Build the deduplicated verbatim card-text and keyword RAG context for ``state``.

    Includes:
    - Player hand, equipped weapon slots, play area, active effect sources, and
      any cards referenced by ``pending_resolution`` options (including discard
      cards, supply cards, and revealed boss/droid deck cards).
    - Top card of every non-empty supply deck in ``market_row``.
    - Active boss rules, active difficulty token rules (when applicable),
      active level token, exhaust trigger, unresolved pending triggers, minions
      in play, visible boss/droid discard piles, and revealed boss deck cards.
    - Active hero (``players[0].ability``) and homeworld (``homeworld.ability``)
      full-power abilities.
    - Exact keyword definitions from ``GameState.keywords`` referenced by the
      injected cards, abilities, and boss rules/tokens.

    Raises ``KeyError`` if an active card instance references a ``card_id``
    missing from ``GameState.card_catalog`` or ``GameState.boss_card_catalog``,
    or if a referenced keyword ID is missing from ``GameState.keywords``.
    """
    card_defs: dict[str, CardDef] = {c.id: c for c in state.card_catalog}
    boss_defs: dict[str, BossCardDef] = {c.id: c for c in state.boss_card_catalog}
    kw_defs: dict[str, KeywordDef] = {k.id: k for k in state.keywords}
    valid_kw_ids = set(kw_defs.keys())

    player_card_ids, boss_card_ids, keyword_ids = _collect_active_card_ids(
        state, card_defs, boss_defs
    )

    player_entries: list[CardTextEntry] = []
    for cid in sorted(player_card_ids):
        if cid not in card_defs:
            raise KeyError(f"Card id {cid!r} not found in GameState.card_catalog")
        cdef = card_defs[cid]
        keyword_ids.update(cdef.keywords)
        player_entries.append(
            CardTextEntry(
                card_id=cdef.id,
                name=cdef.name,
                card_type=cdef.card_type.value,
                cost=cdef.cost,
                set_id=cdef.set_id,
                keywords=cdef.keywords,
                text=cdef.text,
            )
        )

    boss_entries: list[BossCardTextEntry] = []
    for bcid in sorted(boss_card_ids):
        if bcid not in boss_defs:
            raise KeyError(f"Boss card id {bcid!r} not found in GameState.boss_card_catalog")
        bcdef = boss_defs[bcid]
        keyword_ids.update(bcdef.keywords)
        boss_entries.append(
            BossCardTextEntry(
                card_id=bcdef.id,
                name=bcdef.name,
                card_type=bcdef.card_type.value,
                health=bcdef.health,
                set_id=bcdef.set_id,
                keywords=bcdef.keywords,
                text=bcdef.text,
            )
        )

    player = state.players[0]
    homeworld = state.homeworld
    abilities = (
        AbilityTextEntry(
            owner_kind="hero",
            owner_id=player.hero_id,
            name=player.name,
            set_id=player.ability.set_id,
            timing=player.ability.timing.value,
            cost=player.ability.cost,
            text=player.ability.text,
        ),
        AbilityTextEntry(
            owner_kind="homeworld",
            owner_id=homeworld.homeworld_id,
            name=homeworld.name,
            set_id=homeworld.ability.set_id,
            timing=homeworld.ability.timing.value,
            cost=homeworld.ability.cost,
            text=homeworld.ability.text,
        ),
    )
    for ab in abilities:
        if ab.cost == "full_power" and "power_up" in valid_kw_ids:
            keyword_ids.add("power_up")
        keyword_ids.update(_keywords_from_text(ab.text, valid_kw_ids))

    boss = state.boss
    difficulty_rules_text: str | None = None
    for dtok in boss.difficulty_tokens:
        if dtok.difficulty == boss.difficulty:
            difficulty_rules_text = dtok.rules_text
            keyword_ids.update(_keywords_from_text(dtok.rules_text, valid_kw_ids))
            break

    for rule_text in boss.rules:
        keyword_ids.update(_keywords_from_text(rule_text, valid_kw_ids))

    if boss.active_level_token is not None:
        tok = boss.active_level_token
        if tok.instant_text is not None:
            if "instant" in valid_kw_ids:
                keyword_ids.add("instant")
            keyword_ids.update(_keywords_from_text(tok.instant_text, valid_kw_ids))
        if tok.activate_text is not None:
            if "activate" in valid_kw_ids:
                keyword_ids.add("activate")
            keyword_ids.update(_keywords_from_text(tok.activate_text, valid_kw_ids))

    keyword_ids.update(boss.exhaust_trigger.keywords)
    unresolved_triggers = tuple(t for t in boss.pending_triggers if not t.resolved)
    for trig in unresolved_triggers:
        keyword_ids.update(trig.keywords)

    boss_rules = BossRulesContext(
        boss_id=boss.boss_id,
        name=boss.name,
        set_id=boss.set_id,
        difficulty=boss.difficulty.value,
        rules=boss.rules,
        difficulty_rules_text=difficulty_rules_text,
        active_level_token=boss.active_level_token,
        exhaust_trigger=boss.exhaust_trigger,
        pending_triggers=unresolved_triggers,
    )

    keyword_entries: list[KeywordEntry] = []
    for kw_id in sorted(keyword_ids):
        if kw_id not in kw_defs:
            raise KeyError(f"Keyword id {kw_id!r} not found in GameState.keywords")
        kw = kw_defs[kw_id]
        keyword_entries.append(
            KeywordEntry(
                id=kw.id,
                name=kw.name,
                set_id=kw.set_id,
                description=kw.description,
            )
        )

    player_tuple = tuple(player_entries)
    boss_tuple = tuple(boss_entries)
    kw_tuple = tuple(keyword_entries)
    text = _format_card_context(
        player_cards=player_tuple,
        boss_cards=boss_tuple,
        abilities=abilities,
        boss_rules=boss_rules,
        keywords=kw_tuple,
    )
    return CardRagContext(
        player_cards=player_tuple,
        boss_cards=boss_tuple,
        abilities=abilities,
        boss_rules=boss_rules,
        keywords=kw_tuple,
        text=text,
    )
