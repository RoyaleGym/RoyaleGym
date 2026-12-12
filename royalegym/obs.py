"""Observation builders: BattleState -> what the policy sees.

PERSPECTIVE
    Every observation is in the ACTING player's own frame (see protocol.py):
    Red's board is rotated 180 degrees and its towers/crowns/elixir are "own",
    Blue's are "enemy". A mirrored battle therefore yields a bit-identical
    observation for the other seat, which tests assert, so one policy plays both.

FAIR INFORMATION, AND THE ``Reveal``
    Everything a builder writes by default is something a player watching the
    match could write down: the board, their own hand and cycle, the clock, and a
    COUNT of the opponent's elixir kept from the plays they saw and the
    regeneration rate everyone knows (``MatchMemory``). Nothing default-built is
    read out of the half of the state a player cannot see, with one known exception:
    the builders read no status flags, so a unit invisible to its enemy (a Ghost,
    ``STATUS_INVISIBLE``) is still shown to the enemy seat where it stands. Hiding it
    or marking it waits on a measurement of what the live client's opponent sees.

    ``Reveal`` opens that half, one field at a time, for curriculum, distillation
    and debugging. An enabled field ADDS its channels and vector slots; it is
    never present-but-zero, so a fair observation and a cheating one do not even
    have the same width, and a checkpoint cannot quietly be trained on one and
    evaluated on the other. ``ClashParallelEnv.config()`` records the Reveal for
    exactly that reason. The one field that changes a slot instead of adding one
    is ``enemy_elixir``: the fair slot already holds the counted value, and the
    reveal swaps in the value read from the state. The two agree on a played-out
    battle, presses included (tests/test_env_obs.py, tests/test_press_memory.py); a
    disagreement is a bug in the counter, or one of the misses ``MatchMemory`` names and
    flags with ``exact``.

Floats appear here and only here-onwards (policy input). They are computed from
integer state by the same operations for both seats, so the flip is exact.

NO FLOAT MAY DEPEND ON ENTITY LIST ORDER
    ``state.entities`` order is engine-private and is NOT seat-canonical: the Rust
    engine lists entities by storage slot, and slots are reused, so an exactly
    rotation-mirrored battle can list Blue's twins in a different order from Red's.
    Float addition is not associative, so any per-entity float accumulation (or any
    sort whose key omits a feature it then writes) makes obs[blue] != obs[red]. The
    rule: accumulate INTEGERS, convert once; sort rows by every input they are
    built from. Accumulating ``sp[hp channel] += e.hp / HP_SCALE`` in list order
    instead costs a 1 ulp seat mismatch on mirrored states (channels own_hp and
    enemy_hp), measured on both hand-built boards and boards the Rust engine
    played out. ``MatchMemory`` obeys the same rule: integer fine elixir units and
    integer counts, converted once, per seat.

MOST OF AN OBSERVATION IS STRUCTURALLY CONSTANT, AND THAT DECIDES HOW TO READ IT
    Across eight boards differing in a unit's position, a destroyed tower and the
    elixir, 51 of the spatial observation's 11 749 numbers differ. 0.4%. The rest is
    the arena's static planes, the standing towers and an unchanged hand. So the
    greatest pairwise cosine between two observations is about 0.9998 with nothing
    whatever wrong, and a collapse detector that puts a threshold under a cosine is
    measuring how much of the tensor is static rather than whether it discriminates.
    ``measure_variability`` reports both numbers for a given builder and set of
    states, so a consumer can calibrate against its own configuration instead of
    against this paragraph. On the cells that CAN move, those same eight boards sit
    at 0.984.

PLACEMENT LEGALITY IS THE MASK'S JOB, NOT A CHANNEL'S
    The action space is ``Discrete(2305)`` = no-op + 4 hand slots x 18 x 32 tiles,
    so the mask ALREADY states per-slot, per-tile legality exactly. ``own_troop_zone``
    and ``own_building_zone`` restated a coarser version of it and cost two of the
    three ``PlacementOracle.point_grid`` calls the observation made per seat per
    step -- 6.66 calls per ``env.step`` before and 2.66 after, both seats, and
    ``env.step`` itself 766 -> 953 per second on the Rust engine; the mask itself is
    handed to the policy twice instead -- flat as ``action_mask`` for the head, and
    as ``mask_planes`` [4, 32, 18] (the mask minus the no-op, reshaped) for a
    convolutional trunk. ``enemy_troop_zone`` stays: it is about the OPPONENT's
    options and is in no mask.

SPELLS AND STATUS EFFECTS
    What the engine exposes, and nothing it does not: live spell objects
    (``BattleState.spells``: team, card, motion, centre, aim point, flight delay, roll
    progress, hits) and per-entity ``stun_ticks`` / ``knockback_ticks``. Spell
    objects are visible information in the live game (a Fireball in the air, a Log
    rolling), so both seats see both teams' spells. The one exception is where an
    ENEMY spell is aimed: the player chose where to throw their own, but reading
    the opponent's landing point out of a projectile still in flight is a reveal
    (``Reveal.enemy_spell_aim``); ``own_spell_aim`` is unconditional. The spatial
    builder rasterises spells in the ``own_spells``..``enemy_stunned`` channels; the
    entity-list builder adds status features to each entity row and a separate
    ``spells`` array. Not exposed: a spell's hit radius or damage, which the engine
    does not export (use the card one-hot). A unit's buffs and current target, which
    it does export (``EntityState.buffs``, ``target_uid``), are read by the status planes
    (Rage, slow; units on a tower or building) and by the entity rows' ``unit_stats``
    columns (the target's offset); no builder yet reads each buff by name.
    MockEngine resolves spells within a tick and has no status effects, so on it
    those channels and the ``spells`` array are always zero (mock_engine.py WHAT IT
    IS NOT); tests/test_rust_engine.py checks they carry information on RustEngine
    battles.
    KNOCKBACK: ``knockback_ticks`` is a per-entity feature only, never a spatial
    channel. Under the shipped calibration knockback.DURATION_MS = 0 the push is
    instant and the timer is 0 between ticks, so a channel for it would be constant
    zero and unverifiable by any coverage guard.

    STUN IS ALMOST INVISIBLE AT THE DEFAULT DECISION RATE, and that is a measured
    fact rather than a guess. A Zap's stun is 10 ticks; a decision is 10 ticks
    (500 ms at TICK_MS 50). Measured on the Rust engine, a Zap cast at tick k of a
    decision leaves stun_ticks = k (1, 4, 6, 10 for k = 0, 3, 5, 9) at the ONE
    observation that follows, and 0 at every observation after it. So
    ``own_stunned`` / ``enemy_stunned`` fire for at most one step per Zap, and the
    per-entity ``stun_ticks / 100`` feature reads between 0.01 and 0.10 for that one
    step. A policy at 500 ms decisions can barely perceive a stun. At decision_ms 250 (5
    ticks) the same stun shows on one or two observations.
    The features are left as "is stunned NOW", which is what the engine reports and
    what the seat-flip and cell-by-cell tests can check exactly. "Was stunned since
    the last observation" would be the feature a policy could actually use, but it
    is a different thing -- it depends on the decision rate, not only on the state --
    so it is recorded here as an open question rather than taken quietly.
    (Measured with Simulator 1 on the 2026-09-21 build.)
"""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, NamedTuple

import msgspec
import numpy as np
from gymnasium import spaces

from .action import ActionParser, PlacementOracle
from .protocol import (
    ABILITY_BUTTONS,
    DECK_SIZE,
    EMPTY_CARD,
    ENTITY_EXTRA_FIELDS,
    HAND_SIZE,
    RED,
    STATUS_ABILITY_ACTIVE,
    STATUS_BIT_NAMES,
    STATUS_CHARGED,
    STATUS_CLONE,
    STATUS_EVOLVED,
    STATUS_HERO,
    STATUS_HIDDEN,
    STATUS_INVISIBLE,
    STATUS_UNDERGROUND,
    STATUS_WINDUP,
    TEAMS,
    Arena,
    BattleState,
    Calibration,
    CardInfo,
    ElixirLaw,
    Engine,
    EntityKind,
    EntityState,
    Placement,
    PlayerState,
    SpellMotion,
    SpellState,
    TowerSlot,
    ability_row,
    calibration_digest,
    card_is_spell,
    default_calibration,
    default_elixir_law,
    in_the_air,
    status_of,
    to_own,
)

# Observation scaling. Presentation constants for the network, not physics: they
# only decide where a feature saturates, so they are named here rather than read
# from calibration.json, which holds the game's own numbers.
HP_SCALE = 1000.0
SPATIAL_CLIP = 64.0
# Observation keys that are the action mask in one shape or another. They are
# legality rather than representation, so ``measure_variability`` leaves them out.
MASK_OBS_KEYS = ("action_mask", "mask_planes")
LEAK_SCALE = 20.0  # elixir leaked at which ``own_elixir_leaked`` saturates
PLAY_GAP_TICKS = 600.0  # ticks since own last play at which that feature saturates
PLAYS_SCALE = 40.0  # enemy plays at which ``enemy_plays`` saturates
COOLDOWN_SCALE = 600.0  # ticks of an ability's cooldown at which a cooldown field saturates
WAITING_PLAYS = 2  # own plays waiting to run that ``own_waiting_plays`` holds, soonest first
WAIT_TICKS_SCALE = 32.0  # ticks left of a waiting play at which its field saturates
ABILITY_TICKS_SCALE = 200.0  # ticks left in an ability's windup or run at which a plane saturates
BUFF_SLOTS = 6  # buffs per unit an ``EntityListObsBuilder(unit_buffs=True)`` row holds
BUFF_MS_SCALE = 10_000.0  # a buff's ms left at which its column saturates
SPAWN_MS_SCALE = 15_000.0  # a spawner's clock (ms) at which ``spawn_clock`` saturates
SPAWN_WAVE_SCALE = 8.0  # units left in a spawner's wave at which ``spawn_wave_left`` saturates
DASH_TICKS_SCALE = 20.0  # ticks to a dash or its blow at which ``dash_ticks`` saturates


@dataclass(frozen=True)
class Reveal:
    """Which halves of the hidden state a builder is allowed to read.

    All-False (the default) is the fair observation, apart from the invisible units
    the module doc names. Every True field ADDS
    channels or vector slots (see the module doc), except ``enemy_elixir``, which
    swaps the source of the slot that already holds the counted value.
    """

    enemy_elixir: bool = False
    enemy_hand: bool = False
    enemy_next_card: bool = False
    enemy_deck: bool = False
    enemy_spell_aim: bool = False

    @property
    def any_enabled(self) -> bool:
        return any(asdict(self).values())

    def as_dict(self) -> dict[str, bool]:
        """JSON-able, for ``ClashParallelEnv.config()`` and checkpoint metadata."""
        return {k: bool(v) for k, v in asdict(self).items()}


# ---------------------------------------------------------------------------
# The flat vector, shared by both builders
# ---------------------------------------------------------------------------


class VectorField(NamedTuple):
    """One run of slots in the flat vector. ``fair`` is False for a reveal's slots."""

    key: str
    size: int
    doc: str
    fair: bool = True


def vector_layout(
    num_cards: int,
    reveal: Reveal | None = None,
    enemy_last_card: bool = False,
    evolutions: bool = False,
    evolution_progress: bool = False,
    card_status: bool = False,
    button_slots: int = 0,
    enemy_queue: bool = False,
    button_pending: int = 0,
    waiting_plays: bool = False,
    enemy_card_cycle: bool = False,
) -> list[VectorField]:
    """The flat vector, field by field, in order. THE definition of the layout.

    Fair fields come first and in a fixed order, so enabling a reveal never moves
    a fair feature: the slice holding "own elixir" is the same in a fair run and in
    a cheating one. tests/test_env_obs.py asserts the resulting width rather than
    trusting arithmetic done here.

    ``enemy_last_card`` (D2, 2026-09-22; off by default) appends one FAIR field, the
    enemy's last play, at the END of the fair block -- after every fair field that
    existed before it, so turning it on moves no existing fair offset, and before the
    reveal fields, so the fair block stays contiguous. It is fair because anyone
    watching sees what the opponent just played.

    ``evolutions`` (off by default) appends the OWN evolution fields after that, for the
    same reason: ``own_hand_evolved`` and ``own_next_evolved``, and with
    ``evolution_progress`` also ``own_hand_evo_progress``. They are fair because the
    client shows the charge on a player's own cards. The enemy's charge is not shown, so
    nothing here reads it.

    ``card_status`` (off by default) appends ``CARD_STATUS_FIELDS`` after those: every card's
    evolution and hero status, own and enemy (owner 2026-10-03). The own ones are what a player
    knows of its deck; the enemy's are counted from the plays it has seen, as a good player
    does, and never name a card the enemy has not played.

    ``button_slots`` (0, off, by default; ``SpatialObsBuilder(button_index=True)`` sets the
    parser's button count K) appends ``BUTTON_INDEX_FIELDS`` after those: each own ability
    button's card and status BY INDEX k, which the card-keyed fields above cannot say. It is
    the index the action space presses (the mask's tail), so a network can read button k whole.

    ``enemy_queue`` (off by default) appends ``enemy_queue_5_8`` after those: the enemy's cycle
    positions 5..8 as a player who watched its plays deduces them (``MatchMemory.enemy_queue``).

    Then three more, each off by default (2026-11-11): ``button_pending``
    (K, the parser's buttons) appends ``own_button_pending``, which own buttons have a press
    waiting to run; ``waiting_plays`` appends ``own_waiting_plays``, where and when each own
    play waiting to run lands (under a command delay); ``enemy_card_cycle`` appends, per card,
    the plays until it is back in the enemy's hand (from the deduced cycle) and the plays since
    the enemy last played it. All three are what a player knows: its own commands, and the
    enemy's plays it watched.
    """
    rev = reveal or Reveal()
    n = num_cards
    onehot = n + 1  # last index = empty slot / none
    enemy_elixir_doc = (
        "read from the state (Reveal.enemy_elixir)"
        if rev.enemy_elixir
        else "counted from the plays seen and the regeneration rate"
    )
    fields = [
        VectorField("own_elixir", 1, "own elixir / MAX_MANA"),
        VectorField("enemy_elixir", 1, f"enemy elixir / MAX_MANA, {enemy_elixir_doc}"),
        VectorField("own_hand_cards", HAND_SIZE * onehot, "hand slot card one-hot [4 x (n+1)]"),
        VectorField("own_hand_cost", HAND_SIZE, "hand slot elixir cost / MAX_MANA [4]"),
        VectorField("own_hand_affordable", HAND_SIZE, "hand slot affordable now [4]"),
        VectorField(
            "own_hand_pending", HAND_SIZE, "hand slot card has a play waiting to run [4]"
        ),
        VectorField("own_pending_cost", 1, "elixir the own waiting commands hold / MAX_MANA"),
        VectorField("own_next_card", onehot, "cycle position 5 (next card) one-hot [n+1]"),
        VectorField(
            "own_cycle_6_8",
            3 * onehot,
            "cycle positions 6, 7, 8 one-hot [3 x (n+1)]; index n = not deduced yet",
        ),
        VectorField("own_deck", n, "own deck multi-hot [n], as deduced from the cycle so far"),
        VectorField("own_last_card", onehot, "last card own played, one-hot [n+1]; n = none yet"),
        VectorField(
            "own_ticks_since_play",
            1,
            f"ticks since own last play / {PLAY_GAP_TICKS:.0f}, clipped",
        ),
        VectorField(
            "own_elixir_leaked", 1, f"own elixir leaked so far / {LEAK_SCALE:.0f}, clipped"
        ),
        VectorField("enemy_cards_seen", n, "enemy cards played at least once this match [n]"),
        VectorField(
            "enemy_possible_hand",
            n,
            "enemy cards that could be in hand now [n], by the 8-card cycle rule",
        ),
        VectorField(
            "enemy_plays", 1, f"enemy cards played this match / {PLAYS_SCALE:.0f}, clipped"
        ),
        VectorField("own_tower_hp", 3, "own tower hp / max [king, left, right]"),
        VectorField("enemy_tower_hp", 3, "enemy tower hp / max [king, left, right], own-frame"),
        VectorField("crowns", 2, "own crowns / 3, enemy crowns / 3"),
        VectorField("king_active", 2, "own king active, enemy king active"),
        VectorField(
            "clock",
            3,
            "regulation left / regulation, in overtime, overtime left / overtime",
        ),
        VectorField("elixir_rate", 3, "elixir rate one-hot [1x, 2x, 3x]"),
    ]
    if enemy_last_card:
        fields.append(
            VectorField(
                "enemy_last_card", onehot, "last card the enemy played, one-hot [n+1]; n = none yet"
            )
        )
    if evolution_progress and not evolutions:
        raise ValueError("evolution_progress needs evolutions=True: it extends those fields")
    if evolutions:
        fields.append(
            VectorField(
                "own_hand_evolved",
                HAND_SIZE,
                "hand slot puts down its evolved form if played now [4]",
            )
        )
        fields.append(
            VectorField("own_next_evolved", 1, "the next card's next play is its evolved form")
        )
    if evolution_progress:
        fields.append(
            VectorField(
                "own_hand_evo_progress",
                HAND_SIZE,
                "hand slot's evolution counter: plays / the cycle length, 0 without one [4]",
            )
        )
    if card_status:
        fields.extend(card_status_layout(n))
    if button_slots:
        fields.extend(button_index_layout(n, button_slots))
    if enemy_queue:
        fields.append(
            VectorField(
                "enemy_queue_5_8",
                (DECK_SIZE - HAND_SIZE) * onehot,
                "enemy cycle positions 5-8 one-hot [4 x (n+1)], from its plays; n = not deduced",
            )
        )
    if button_pending:
        fields.append(
            VectorField(
                "own_button_pending",
                button_pending,
                "own ability button k has a press waiting to run [K]",
            )
        )
    if waiting_plays:
        fields.append(
            VectorField(
                "own_waiting_plays",
                WAITING_PLAYS * 5,
                f"own plays waiting to run, soonest first [{WAITING_PLAYS} x (present, x_own / "
                f"width, y_own / height, ticks left / {WAIT_TICKS_SCALE:.0f}, cost / MAX_MANA)]",
            )
        )
    if enemy_card_cycle:
        fields.append(
            VectorField(
                "enemy_card_cycle",
                2 * n,
                "per card: plays until back in the enemy's hand / 4 from the deduced cycle (0 in "
                "hand or not deduced) [n], then (plays since the enemy last played it + 1) / 8, "
                "1 past the last 8 plays, 0 never played [n]",
            )
        )
    if rev.enemy_hand:
        fields.append(
            VectorField(
                "enemy_hand_cards",
                HAND_SIZE * onehot,
                "enemy hand one-hot [4 x (n+1)] (Reveal.enemy_hand)",
                fair=False,
            )
        )
    if rev.enemy_next_card:
        fields.append(
            VectorField(
                "enemy_next_card",
                onehot,
                "enemy next card one-hot [n+1] (Reveal.enemy_next_card)",
                fair=False,
            )
        )
    if rev.enemy_deck:
        fields.append(
            VectorField(
                "enemy_deck", n, "enemy deck multi-hot [n] (Reveal.enemy_deck)", fair=False
            )
        )
    return fields


def vector_fields(
    num_cards: int,
    reveal: Reveal | None = None,
    enemy_last_card: bool = False,
    evolutions: bool = False,
    evolution_progress: bool = False,
    card_status: bool = False,
    button_slots: int = 0,
    enemy_queue: bool = False,
    button_pending: int = 0,
    waiting_plays: bool = False,
    enemy_card_cycle: bool = False,
) -> list[tuple[str, int]]:
    """``(description, size)`` per field, in order. The suite checks the sizes add up."""
    return [
        (f"{f.key}: {f.doc}", f.size)
        for f in vector_layout(
            num_cards, reveal, enemy_last_card, evolutions, evolution_progress, card_status,
            button_slots, enemy_queue, button_pending, waiting_plays, enemy_card_cycle,
        )
    ]


def card_status_layout(n: int) -> list[VectorField]:
    """The ``card_status`` fields, in order: per card id [n] unless a size says otherwise."""
    return [
        VectorField("own_deck_all", n, "own deck multi-hot [n], the whole deck (PlayerState.deck)"),
        VectorField("own_deck_evo", n, "own deck cards in their evolution form [n]"),
        VectorField("own_deck_hero", n, "own deck cards in their hero form [n]"),
        VectorField("own_hand_evo", HAND_SIZE, "hand slot's card is in its evolution form [4]"),
        VectorField("own_hand_hero", HAND_SIZE, "hand slot's card is in its hero form [4]"),
        VectorField("own_next_form", 2, "the next card is in its evolution form, its hero form"),
        VectorField("own_evo_progress", n, "own evolution counter: plays / its cycle [n]"),
        VectorField("own_evo_next", n, "own card's next play is its evolved form [n]"),
        VectorField("own_button", n, "own ability button, by its card [n]"),
        VectorField("own_button_available", n, "own button would be taken but for elixir [n]"),
        VectorField("own_button_spent", n, "own button's last charge is used [n]"),
        VectorField(
            "own_button_cooldown", n, f"own button's cooldown left / {COOLDOWN_SCALE:.0f} ticks [n]"
        ),
        VectorField("enemy_seen_evolved", n, "enemy card played in its evolution form [n]"),
        VectorField("enemy_seen_hero", n, "enemy card played in its hero form [n]"),
        VectorField(
            "enemy_evo_progress",
            n,
            "enemy basic plays since its last evolved play / the card's evo_cycle [n]",
        ),
        VectorField("enemy_evo_next", n, "enemy card's next play would be evolved, by count [n]"),
        VectorField("enemy_button_spent", n, "enemy button's last charge is used [n]"),
        VectorField(
            "enemy_button_cooldown",
            n,
            f"enemy button's cooldown left / {COOLDOWN_SCALE:.0f} ticks [n]",
        ),
    ]


#: The ``card_status`` field names, in order. Written by ``build_vector`` from the state and
#: the builder's ``EnemyForms``, like ``BOARD_FIELDS``; ``fair_fields`` does not produce them.
CARD_STATUS_FIELDS = tuple(f.key for f in card_status_layout(1))


def button_index_layout(n: int, k: int) -> list[VectorField]:
    """The ``button_index`` fields, in order: own ability button k's card and status, K = k."""
    return [
        VectorField(
            "own_button_cards",
            k * (n + 1),
            f"own button k's card one-hot [{k} x (n+1)], like own_hand_cards; n = no button",
        ),
        VectorField(
            "own_button_available_by_index", k, f"own button k would be taken but for elixir [{k}]"
        ),
        VectorField(
            "own_button_spent_by_index", k, f"own button k's last charge is used [{k}]"
        ),
        VectorField(
            "own_button_cooldown_by_index",
            k,
            f"own button k's cooldown left / {COOLDOWN_SCALE:.0f} ticks [{k}]",
        ),
    ]


#: The ``button_index`` field names, in order (``SpatialObsBuilder(button_index=True)``).
BUTTON_INDEX_FIELDS = tuple(f.key for f in button_index_layout(1, 1))


def vector_offsets(
    num_cards: int,
    reveal: Reveal | None = None,
    enemy_last_card: bool = False,
    evolutions: bool = False,
    evolution_progress: bool = False,
    card_status: bool = False,
    button_slots: int = 0,
    enemy_queue: bool = False,
    button_pending: int = 0,
    waiting_plays: bool = False,
    enemy_card_cycle: bool = False,
) -> dict[str, slice]:
    """``key -> slice`` into the flat vector, so nothing has to count slots by hand."""
    out: dict[str, slice] = {}
    at = 0
    for f in vector_layout(
        num_cards, reveal, enemy_last_card, evolutions, evolution_progress, card_status,
        button_slots, enemy_queue, button_pending, waiting_plays, enemy_card_cycle,
    ):
        out[f.key] = slice(at, at + f.size)
        at += f.size
    return out


# ---------------------------------------------------------------------------
# What a player watching the match remembers
# ---------------------------------------------------------------------------


def cards_that_left(before: Sequence[int], after: Sequence[int]) -> list[int]:
    """Cards played, read from hand slots changing. Slot order: see ``MatchMemory``."""
    if len(before) != len(after):
        return []
    return [b for b, a in zip(before, after, strict=True) if b != a and b != EMPTY_CARD]


def _units_by_side(state: BattleState, team: int) -> list[dict[int, int]]:
    """Each side's units on the board as uid -> card id, ``team``'s first, less a Clone's
    copies, which hold no button (``MatchMemory.units``)."""
    out: list[dict[int, int]] = [{}, {}]
    for e in state.entities:
        if (status_of(e) or 0) & STATUS_CLONE:
            continue  # a copy carries its card, but its death is no champion's
        out[0 if e.team == team else 1][e.uid] = e.card_id
    return out


def presses_seen(
    before: Sequence[Sequence[int]], after: Sequence[Sequence[int]], standing: set[int]
) -> list[int]:
    """The costs of the ability presses one side made between two observations of its
    ``abilities`` rows, button by button: a charge turning spent (a hero's, and from royalesim
    0.1.68 every champion's last), or a champion's button going dark while the champion still
    stands (the Boss Bandit's first press, whose charge comes back). ``standing``: the
    champions' card ids of that side's units on the board of which no unit but a Clone's copy
    left it between the two observations (``MatchMemory.observe``). A button gone dark with a
    unit of its card gone is a death, not a press: an evolved Archer Queen's Rangers carry her
    card and can outlive her. A hero's button also goes dark unpressed (its Tomb's or its
    Flag's window closing, its Warp with no pick), so a hero is never in ``standing``: its
    press turns its charge spent. See ``MatchMemory``."""
    out = []
    for b, a in zip(map(ability_row, before), map(ability_row, after), strict=False):
        spent = not b.spent and a.spent
        dark = b.available and not a.available and not a.spent and a.card_id in standing
        if spent or dark:
            out.append(a.cost)
    return out


#: The ledger keys that decide when an elixir producer pays (RoyaleSim ``mana_pass``) and what a
#: death pays (``phase_reap``), each with the arms ``MatchMemory.count_income`` follows. A
#: calibration on another arm is refused rather than counted wrong.
INCOME_KEYS: Mapping[str, tuple[Any, ...]] = MappingProxyType({
    "economy.PRODUCTION_AT_CAP": ("held_reload_on_release",),
    "economy.PRODUCTION_OVERFLOW": ("clamped_remainder_lost",),
    "economy.MANA_ON_DEATH_TRIGGER": ("any_death",),
    "economy.PRODUCTION_RATE_IN_DOUBLE_ELIXIR": ("fixed_interval", "scaled_with_elixir_rate"),
    "economy.STUN_PAUSES_PRODUCTION": (True, False),
    "economy.PRODUCTION_SPAWN_SPEED": ("tick_ms", "buffed"),
    # When a stun's and a buff's time comes off: after the tick's payouts, or before them.
    "status.BUFF_EXPIRY_TICK_ALIGNMENT": ("ceil_from_next_tick", "one_tick_short"),
})
#: The arm a ledger without the key runs. Before royalesim 0.1.69 there is no
#: economy.PRODUCTION_SPAWN_SPEED, and a producer's timer steps a whole tick whatever its buffs.
INCOME_KEYS_ABSENT: Mapping[str, Any] = MappingProxyType({
    "economy.PRODUCTION_SPAWN_SPEED": "tick_ms",
})


def spawn_speed_pct(columns: Sequence[int]) -> int:
    """The per cent a unit's buffs put its spawn clock at, from their SpawnSpeedMultiplier
    columns (RoyaleSim's composition law, ``status.rs compose`` on 100): the strongest speed-up
    times the strongest slow, truncated, and a blank column (0) skipped. 130 under a Rage, 70
    under an Ice Wizard's slow, 0 under a -100 row, 100 with none."""
    up, down = 100, 0
    for m in columns:
        if m > 0:
            up = max(up, m)
        elif m < 0:
            down = max(down, -m)
    return max(0, min(100, 100 - down)) * up // 100


#: One producer over an interval (``MatchMemory._income_interval``): its record, whether a stun
#: the last observation did not show began in the interval, and its timer's per cent of a step on
#: each tick of the interval (None: 100 on every one).
Walking = tuple[list[Any], bool, list[int] | None]


class IncomeLaw(NamedTuple):
    """How a producer's payout timer runs, from the calibration (``INCOME_KEYS``)."""

    step_ms: tuple[int, int, int]  # the timer's step per tick at 1x, 2x and 3x elixir
    stun_pauses: bool  # a stunned producer holds its timer
    # economy.PRODUCTION_SPAWN_SPEED = buffed: each buff kind's SpawnSpeedMultiplier column, by
    # the name an entity row's ``buffs`` entry carries, as sorted (name, column) pairs; a column
    # of None is one the card table does not give. None under tick_ms: the timer ignores buffs.
    spawn_speed: tuple[tuple[str, int | None], ...] | None = None
    # status.BUFF_EXPIRY_TICK_ALIGNMENT: 1 when a tick's countdown of stuns and buffs runs before
    # its payouts (one_tick_short), 0 when after them (ceil_from_next_tick).
    lead: int = 0
    # economy.PRODUCTION_SPAWN_SPEED = buffed: the times each kind with a nonzero column is hung
    # for (``RustEngine.buff_times``), as sorted (name, ((ms, once), ...)) pairs, by which a
    # buff that lands between two observations is dated (``MatchMemory._landed``). None under
    # tick_ms.
    buff_times: tuple[tuple[str, tuple[tuple[int, bool], ...]], ...] | None = None

    def is_old_header(self, saved: Any) -> bool:
        """Whether ``saved``, the income law a memory's header holds (as msgpack gives it back),
        is this law as royalegym 0.1.36 and earlier saved it. Those versions kept the first two
        fields alone and ran on what the later ones hold by default: they read neither
        economy.PRODUCTION_SPAWN_SPEED (tick_ms) nor status.BUFF_EXPIRY_TICK_ALIGNMENT
        (ceil_from_next_tick). Later versions save every field (``ObsBuilder.save_memory``)."""
        later = tuple(self._field_defaults[name] for name in self._fields[2:])
        if tuple(self)[2:] != later or not isinstance(saved, list) or len(saved) != 2:
            return False
        # As msgpack gives it back, which turns the step tuple into a list.
        return bool(msgspec.msgpack.decode(msgspec.msgpack.encode(list(self)[:2])) == saved)

    @classmethod
    def load(
        cls,
        calibration: Calibration,
        law: ElixirLaw,
        overrides: Mapping[str, Any] | None = None,
        spawn_speed: Mapping[str, int | None] | None = None,
        buff_times: Mapping[str, Mapping[int, bool]] | None = None,
    ) -> IncomeLaw:
        """The arms ``calibration`` runs, each ``overrides`` key (an engine's own
        ``calibration_overrides``) winning over the file's, and a key the file lacks running
        ``INCOME_KEYS_ABSENT``'s arm. ``spawn_speed``: each buff kind's SpawnSpeedMultiplier
        column (``RustEngine.buff_spawn_speeds``), read under economy.PRODUCTION_SPAWN_SPEED =
        buffed. A kind it does not give (every kind, when it is None) is one the count cannot
        follow: a producer seen carrying it turns ``exact`` False. ``buff_times``: the times
        each kind is hung for (``RustEngine.buff_times``), kept for the kinds whose column moves
        the timer; a kind without them (all, when it is None) that lands between two
        observations is taken to land in the interval's first tick."""
        given = overrides or {}
        arms = {}
        for key, allowed in INCOME_KEYS.items():
            section, name = key.split(".", 1)
            if key in given:
                value = given[key]
            elif name not in calibration.raw.get(section, {}) and key in INCOME_KEYS_ABSENT:
                value = INCOME_KEYS_ABSENT[key]
            else:
                value = calibration.value(key)
            if not any(value == a and type(value) is type(a) for a in allowed):
                raise ValueError(
                    f"elixir_income counts {key} as {list(allowed)}, and this calibration runs "
                    f"{value!r}: the counted bars would not be the engine's"
                )
            arms[key] = value
        dt = law.tick_ms
        # scaled_with_elixir_rate: the engine steps the timer by the regen's own ratio while
        # the regen runs faster, its 2x rate in triple elixir too (``mana_pass``).
        fast = (
            dt * law.gain_2x // law.gain_1x
            if arms["economy.PRODUCTION_RATE_IN_DOUBLE_ELIXIR"] == "scaled_with_elixir_rate"
            else dt
        )
        speeds = dated = None
        if arms["economy.PRODUCTION_SPAWN_SPEED"] == "buffed":
            speeds = tuple(sorted(
                (str(k), None if v is None else int(v)) for k, v in (spawn_speed or {}).items()
            ))
            moving = {k for k, v in speeds if v}
            dated = tuple(sorted(
                (str(k), tuple(sorted((int(t), bool(once)) for t, once in v.items())))
                for k, v in (buff_times or {}).items()
                if str(k) in moving
            ))
        lead = int(arms["status.BUFF_EXPIRY_TICK_ALIGNMENT"] == "one_tick_short")
        return cls(
            (dt, fast, fast), bool(arms["economy.STUN_PAUSES_PRODUCTION"]), speeds, lead, dated
        )


class MatchMemory:
    """One seat's memory of the match so far, kept from the states it is shown.

    Everything here is derivable by a human watching: which cards the opponent has
    played and when, where their cycle therefore is, how much elixir they must
    have, and the player's own cycle, last play and wasted regeneration.

    THE ENEMY ELIXIR COUNT is the reason this class exists. It is seeded once, at
    the start of the match, from the opponent's bar -- the starting amount is
    public, and a curriculum start that hands one side extra elixir is equally
    public -- and never read again. From there it is the engine's own arithmetic
    (``protocol.ElixirLaw``): pay for each play seen, then regenerate over the
    ticks that passed, clamped at the cap. Integer fine units throughout, so the
    count is bit-exact against the bar the engine keeps rather than approximately
    right (tests/test_env_obs.py plays a battle out and compares the two every
    step, in both directions).

    HOW A PLAY IS SEEN. A play is a public event -- a unit appears, a spell is
    cast -- and it is read here from the player's hand changing between two
    observed states, which names the same event and names the CARD exactly. Two
    consequences, both deliberate: a deck holding the same card twice can hide a
    play (a real deck is eight distinct cards, and ``random_deck`` draws without
    replacement), and when states are sampled with GAPS rather than every decision,
    several plays inside one gap are attributed in hand-slot order -- own-frame, so
    still identical for the two seats of a mirrored battle, but not necessarily the
    order they happened in.

    UNDER A COMMAND DELAY, with the engine's run reports (``observe``'s ``runs``, which the env
    passes), a play is read from its run instead: the run is the public event, and the hand may
    change before it (royalesim 0.1.60's match.DELAYED_PLAY_HAND = client16635_cycles_at_touch
    cycles a delayed play's card at its touch). The own cycle still follows the own hand.

    AND A PRESS. An ability press (a hero's, a champion's) is paid from the bar and changes
    no hand slot, so it is read from the side's ``abilities`` rows instead, which name the
    same public event: a charge turns spent, or a champion's button goes dark while it stands
    and no unit of its card left the board (``presses_seen``). It costs the row's price, dated
    like a play, and is no play: the cycle, the last play a Mirror copies and the play counts
    stay as they were. Uncharged, one enemy Golden Knight press left the count 1000 high for
    the rest of the match (found by the docs session, 2026-09-29). A press whose unit dies
    before its effect takes place is given back, and where the engine reports that
    (``observe``'s ``refunds``, which the env passes) the count credits it on its tick.

    AND THE ELIXIR THE BOARD PAYS, when asked (``count_income``, which
    ``SpatialObsBuilder(elixir_income=True)`` calls). An Elixir Collector pays its side one elixir
    every so often and one more when it dies; each piece of an Elixir Golem pays the OTHER side
    when it dies. All of it is public: a player sees the building land, the stun that holds it,
    the Rage or the slow on it, the pump and the death. Without it the count reads low by every
    payout and ``exact`` goes False at the first one. With it each producer is followed as
    RoyaleSim's ``mana_pass`` runs it: the timer starts when its deploy ends (``deploy_ticks``),
    steps on every tick it is not stunned (``stun_ticks``), and a payout that falls due while its
    side holds the cap waits for the first tick below it. Under royalesim 0.1.69's
    economy.PRODUCTION_SPAWN_SPEED = buffed each step is a tick put through its buffs
    (``spawn_speed_pct`` of the SpawnSpeedMultiplier column of each row its ``buffs`` name, from
    the card table): 65 ms under a Rage, 35 under an Ice Wizard's slow, none under a -100 row. A
    state shows the stuns and buffs that act on its own tick's payout: the engine counts them down,
    and lands new ones, after it. A death is paid when the unit is gone from the state. A buff
    whose SpawnSpeedMultiplier the card table does not give cannot be followed: a producer seen
    carrying one turns ``exact`` False.

    What lands between two observations the states date only so far. A buff is dated from its ms
    left: hung for ``t`` ms, it shows ``t`` on the first state after it lands, so it landed
    ``(t - ms) / tick_ms`` ticks before. That holds where just one of the times the card table
    hangs its kind for (``RustEngine.buff_times``) puts the landing inside the interval, and every
    record giving that time hangs it once, as an Ice Wizard's shot (2500 ms) and a Snowball (3000)
    do: on the 15.535, 16.635 and 17.456 tables their slow is dated exactly at any cadence up to
    10 ticks, beyond which two times can fit. Anything else is taken to land in the interval's
    first tick and act from its second: a stun; a Rage, whose area hangs it again every 300 ms, so
    its ms left dates only the last hit; a buff two times fit. That is exact for anything observed
    every tick and for what lands on its cast tick at an observation (a Zap, a Freeze), and at the
    env's 10 a Rage spell cast at an observation lands on an interval's first tick, but anything
    that lands later in the interval is dated early. Of two of one buff landing in one interval
    only the later shows: it is dated alone, so the earlier one acts late, from the later's tick.
    A stun or a buff that lands and runs out between two observations, as a Zap's 10-tick stun
    does under a longer cadence, is not seen at all. A Collector whose deploy ends between two
    observations, which takes them 20 ticks or
    more apart, is started at the later one, and a death is paid at the observation that shows
    it, which is the same bar unless a payout fell due in between. Each can put a payout on
    another tick than the engine's, and then the bars disagree and ``exact`` goes False.

    AND IT SAYS WHEN IT CANNOT BE EXACT. ``exact`` goes False, and stays False for
    the match, the moment the count disagrees with the bar it is modelling -- on
    EITHER side. Three things make that happen: a play was missed (a deck that repeats
    a card can hide one, because a play that swaps a card for itself changes no hand
    slot), a press was missed (read off the rows, a hero or champion pressed and killed
    between two observations shows only its death; the env hands ``observe`` the presses
    it saw accepted, so its memories cannot miss one), or the engine's elixir law is not
    the one in calibration.json.

    The enemy half of that check is the ONE place this class looks at the
    opponent's bar, and it does exactly one thing with it: set a boolean. The value
    is never read into ``foe_fine`` and never reaches an observation -- a wrong
    count is left wrong rather than quietly repaired, because repairing it is the
    cheat. Checking only the own bar was not enough and the gap was not theoretical:
    with a normal deck on one side and a repeating deck on the other, the own bar
    stays perfect while the enemy count drifts, and ``exact`` stayed True while the
    number it certified was wrong. The own bar IS resynced, since it is visible
    anyway, so it stops drifting further.

    IDEMPOTENT BY TICK. ``observe`` advances nothing when the state's tick has not
    moved, so building the same state twice -- which the seat-flip and list-order
    gates do dozens of times -- cannot drift. A tick that moves BACKWARDS re-seeds,
    because in a running battle the clock does not go back.

    THAT BACKWARDS-TICK RULE IS A BACKSTOP, NOT THE GUARANTEE. ``BattleState``
    carries no episode identity, so nothing in it distinguishes a new battle that
    starts at a HIGHER tick -- a Snapshot resume, or a MatchSetup with
    ``start_tick`` past the last episode's end -- from the same battle continuing.
    The guarantee is ``ObsBuilder.reset``, which the env calls on every episode and
    which forgets everything. A caller that drives builders itself must call it.
    """

    def __init__(self, num_cards: int, law: ElixirLaw) -> None:
        self.num_cards = num_cards
        self.law = law
        self.cost: list[int] = [0] * num_cards
        # A MIRROR costs the card it copies plus its own one (match.MIRROR_COST_RULE), and it
        # copies its side's last ACCEPTED play that was not a Mirror (match.MIRROR_RECORD, the
        # engine's ``mirror_target``). Both are public: every play is. [own, enemy].
        self.is_mirror: list[bool] = [False] * num_cards
        # The champions' card ids (``presses_seen``: only a champion's button going dark can be a
        # press); None until bound, or when the catalogue cannot say, and then any card's can.
        self.champions: frozenset[int] | None = None
        self.last_play: list[int] = [EMPTY_CARD, EMPTY_CARD]
        self.tick = -1
        self.exact = True
        self.own_fine = 0
        self.foe_fine = 0
        self.leak_fine = 0
        self.own_hand: list[int] = []
        self.foe_hand: list[int] = []
        # Own cycle positions 5..8. Position 5 is ``next_card`` and always known;
        # 6..8 start unknown and are learned one per play as the queue rotates.
        self.own_cycle: list[int] = [EMPTY_CARD] * (DECK_SIZE - HAND_SIZE)
        self.own_deck = np.zeros(num_cards, dtype=bool)
        self.own_last_card = EMPTY_CARD
        self.own_last_play_tick = -1
        self.foe_seen = np.zeros(num_cards, dtype=bool)
        self.foe_plays = 0
        # The enemy's last plays, oldest first, up to a deck's worth: the last four are the cards
        # behind its hand (``enemy_possible_hand``), and with a slot waiting for its refill the
        # cards behind the hand reach one further back (``enemy_queue``).
        self.foe_recent: list[int] = []
        self.unaffordable = [0, 0]  # plays the counted bar could not pay: own, enemy
        # Each side's ability rows as last seen, [own, enemy]; None until a state shows them.
        self.rows: list[list[list[int]] | None] = [None, None]
        # Each side's units as last seen, uid -> card id, [own, enemy]; None until a state shows
        # them. A button gone dark is a press only if no unit of its card left since
        # (``presses_seen``). Not saved: ``load_memory`` reads it off the state it restores into.
        self.units: list[dict[int, int] | None] = [None, None]
        # THE COMMAND DELAY, [own, enemy] ticks (``ObsBuilder.command_delay``): a play or a
        # press accepted on tick T runs, and is paid, on T + delay. The waiting commands the
        # last state showed, and the presses accepted and not run yet as (tick, elixir).
        self.delay = [0, 0]
        self.waiting: list[list[list[int]]] = [[], []]
        self.press_queue: list[list[tuple[int, int]]] = [[], []]
        # What each unit type pays, by EntityState.unit_type, in fine units: (one payout, ms
        # between payouts, to its side on death, to the other side on death); None counts no
        # income (``count_income``). Bound, like the costs: not saved.
        self.income: dict[int, tuple[int, int, int, int]] | None = None
        self.income_law: IncomeLaw | None = None

    def bind(self, cards: Sequence[CardInfo]) -> None:
        self.cost = [c.elixir for c in cards]
        self.is_mirror = [c.placement == Placement.MIRROR for c in cards]
        self.champions = (
            None
            if any(c.champion is None for c in cards)
            else frozenset(c.card_id for c in cards if c.champion)
        )

    def count_income(
        self, mana: Mapping[int, tuple[int, int, int, int]], income_law: IncomeLaw
    ) -> None:
        """Count the elixir the board pays into both bars (the class doc): ``mana`` is
        ``RustEngine.unit_mana`` by unit-type index, its payouts in thousandths of an elixir.

        Off by default, and while it is off this memory keeps exactly the fields it always
        did, so a memory saved by an earlier royalegym still loads. On, it also keeps
        ``producers`` (each producer's [uid, team, unit type, first tick its timer steps,
        timer ms, first tick it is no longer stunned], and under economy.PRODUCTION_SPAWN_SPEED
        = buffed one more: its ``buffs`` as the last observation showed them, [[name, ms left],
        ...]) and ``payers`` (each unit on the board whose death pays: [uid, team, unit type]).
        """
        scale = self.law.scale
        table = {}
        for unit_type, (each, period_ms, own, other) in mana.items():
            fine = [m * scale // 1000 for m in (each, own, other)]
            if any(f * 1000 != m * scale for f, m in zip(fine, (each, own, other), strict=True)):
                raise ValueError(f"unit type {unit_type} pays {mana[unit_type]}: not exact here")
            if each and period_ms <= 0:
                raise ValueError(f"unit type {unit_type} pays {each} every {period_ms} ms")
            table[int(unit_type)] = (fine[0], int(period_ms), fine[1], fine[2])
        self.income = table
        self.income_law = income_law
        self.producers: list[list[Any]] = []
        self.payers: list[list[int]] = []

    # -- lifecycle ----------------------------------------------------------

    def seed(self, state: BattleState, team: int) -> None:
        """Start of a match: everything forgotten, the two bars read once."""
        me, foe = state.players[team], state.players[1 - team]
        self.start(
            state.tick, me.elixir_milli, foe.elixir_milli, me.hand, me.next_card, foe.hand
        )
        self.rows = [list(me.abilities), list(foe.abilities)]
        self.see_units(state, team)
        self.waiting = [list(me.pending), list(foe.pending)]
        # A press already waiting is paid when it runs: its tick is the state's plus its
        # ticks left, and its cost is the row's.
        self.press_queue = [
            [(state.tick + row[4], row[5]) for row in p.pending if row[0] == 1] for p in (me, foe)
        ]
        if self.income is not None:
            self._income_settle(state, team)

    def see_units(self, state: BattleState, team: int) -> None:
        """Take each side's units on the board from ``state`` (``units``), as the last seen."""
        self.units = _units_by_side(state, team)

    def start(
        self,
        tick: int,
        own_elixir_milli: int,
        enemy_elixir_milli: int,
        own_hand: Sequence[int],
        next_card: int,
        enemy_hand: Sequence[int] | None = None,
    ) -> None:
        """``seed`` without a state: the start of a match, from what a player sees at it.

        Both bars are public at the start, and so is the player's own hand. The enemy
        hand is only used by ``observe`` to notice plays, so a caller that feeds dated
        plays to ``advance`` instead leaves it out.
        """
        self.tick = tick
        self.exact = True
        self.own_fine = self.law.seed_fine(own_elixir_milli)
        self.foe_fine = self.law.seed_fine(enemy_elixir_milli)
        self.leak_fine = 0
        self.own_hand = list(own_hand)
        # Not given (a caller feeding dated plays to ``advance``): unknown, so no slot of it
        # counts as waiting for a refill (``enemy_queue``).
        self.foe_hand = list(enemy_hand) if enemy_hand is not None else []
        self.own_cycle = [next_card] + [EMPTY_CARD] * (DECK_SIZE - HAND_SIZE - 1)
        self.own_deck = np.zeros(self.num_cards, dtype=bool)
        self.own_last_card = EMPTY_CARD
        self.own_last_play_tick = -1
        self.foe_seen = np.zeros(self.num_cards, dtype=bool)
        self.foe_plays = 0
        self.foe_recent = []
        self.unaffordable = [0, 0]
        self.last_play = [EMPTY_CARD, EMPTY_CARD]
        self.rows = [None, None]
        self.units = [None, None]
        self.waiting = [[], []]
        self.press_queue = [[], []]
        if self.income is not None:
            self.producers = []
            self.payers = []
        self._note_own_cards()

    def observe(
        self,
        state: BattleState,
        team: int,
        presses: Sequence[tuple[int, int]] | None = None,
        runs: Sequence[tuple[int, int, str, int, int]] | None = None,
        refunds: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> None:
        """Advance to ``state``. A no-op unless the clock moved forward.

        ``presses``, where the caller has them, are the ability presses accepted since the
        last observation, each ``(team, button)``: the env's own results, the same public
        event a player sees. They are charged at the price the button's row showed, and are
        exact at any gap. Without them the presses are read off the rows (``presses_seen``),
        which misses a unit pressed and killed between two observations.

        ``runs``, where the engine reports them (``RustEngine.step_commands_run``), are the
        delayed commands that ran or were dropped since the last observation, each ``(tick,
        team, kind, what, reason)``. For a side with a command delay they replace ``presses``
        AND the hand: a press or a play is charged when it RAN (reason 0), at the tick it ran,
        so one the engine refused when it came to run (a hero dead, a point no longer legal)
        is never charged, and the enemy sees a play at its run, the public event. The hand
        cannot say it: under royalesim 0.1.60's match.DELAYED_PLAY_HAND =
        client16635_cycles_at_touch a delayed play's card leaves the hand at its touch, which
        the client does not show of an opponent (tests/test_delayed_play_hand.py). The own
        cycle still follows the own hand, which the player sees; the enemy hand is not read at
        all, so ``enemy_queue`` counts no enemy slot waiting for its refill.

        ``refunds``, where the engine reports them (``RustEngine.step_refunds``), are the presses
        it gave back since the last observation, each ``(tick, team, card_id, cost)``: a unit
        that died after its press and before the effect took place. Each is credited on its
        tick: the engine credits it after that tick's regeneration, each capped at the bar's
        maximum, and two capped gains give the same bar in either order, so the count takes it
        with the regeneration. A player sees the unit fall before its effect and knows the rule.
        Without them a press is paid whether or not its effect took place.
        """
        if self.tick < 0 or state.tick < self.tick:
            self.seed(state, team)
            return
        if state.tick == self.tick:
            return
        me, foe = state.players[team], state.players[1 - team]
        last = state.tick - 1
        units, self.units = self.units, _units_by_side(state, team)
        plays_by_side: list[list[tuple[int, int]]] = []
        presses_by_side: list[list[tuple[int, int]]] = []
        for side, (p, hand) in enumerate(((me, self.own_hand), (foe, self.foe_hand))):
            before, self.rows[side] = self.rows[side], list(p.abilities)
            if presses is not None:
                shown = before if before is not None else p.abilities
                seen = [
                    ability_row(shown[k]).cost
                    for t, k in presses
                    if t == p.team and 0 <= k < len(shown)
                ]
            elif before is not None:
                now, then = self.units[side], units[side] or {}
                gone = {card for uid, card in then.items() if uid not in now}
                standing = set(now.values()) - gone
                if self.champions is not None:
                    standing &= self.champions
                seen = presses_seen(before, p.abilities, standing)
            else:
                seen = []
            # The engine pays every accepted command before the first tick of a step, so a
            # play or a press accepted at the earlier observation is paid there -- or, under
            # a command delay, the delay later, when it runs. A play is seen when its card
            # leaves the hand, which is when it runs: one the last state showed waiting runs
            # its ticks left after that state, and one accepted since runs the delay after.
            by_runs = runs is not None and self.delay[side] > 0
            left = [] if by_runs and side == 1 else cards_that_left(hand, p.hand)
            if by_runs:
                # What ran, from the engine: the plays it paid, at the tick it paid them. The own
                # hand still names the own cycle (``cycled``), at the touch the player sees.
                plays = [
                    (min(max(tick, self.tick), last), what)
                    for tick, who, kind, what, reason in runs
                    if who == p.team and kind == "deploy" and reason == 0
                ]
                if side == 0:
                    cycled = left
            else:
                waiting = list(self.waiting[side])
                plays = []
                for card in left:
                    due = self.tick + self.delay[side]
                    for i, row in enumerate(waiting):
                        if row[0] == 0 and row[1] == card:
                            due = self.tick + row[4]
                            del waiting[i]
                            break
                    plays.append((min(max(due, self.tick), last), card))
                if side == 0:
                    cycled = None
            plays_by_side.append(plays)
            self.waiting[side] = list(p.pending)
            if by_runs:
                # What ran, from the engine: the presses it paid, at the tick it paid them.
                shown = before if before is not None else p.abilities
                presses_by_side.append([
                    (min(max(tick, self.tick), last), ability_row(shown[what - HAND_SIZE]).cost)
                    for tick, who, kind, what, reason in runs
                    if who == p.team
                    and kind == "ability"
                    and reason == 0
                    and 0 <= what - HAND_SIZE < len(shown)
                ])
                self.press_queue[side] = []
                continue
            queue = self.press_queue[side] + [(self.tick + self.delay[side], c) for c in seen]
            presses_by_side.append([(max(due, self.tick), c) for due, c in queue if due <= last])
            self.press_queue[side] = [(due, c) for due, c in queue if due > last]
        for side, p in enumerate((me, foe)):
            presses_by_side[side] += [
                (min(max(when, self.tick), last), -cost)
                for when, who, _, cost in refunds or ()
                if who == p.team
            ]
        walking = self._income_interval(state, team) if self.income is not None else None
        self.advance(
            state.tick,
            state.regular_ticks,
            state.overtime,
            plays_by_side[0],
            plays_by_side[1],
            own_presses=presses_by_side[0],
            foe_presses=presses_by_side[1],
            producers=walking,
            own_cycled=cycled,
        )
        if self.income is not None:
            self._income_settle(state, team)
        if self.law.to_milli(self.own_fine) != me.elixir_milli:
            self.exact = False
            self.own_fine = self.law.seed_fine(me.elixir_milli)
        if self.law.to_milli(self.foe_fine) != foe.elixir_milli:
            self.exact = False
        # Under a delay with run reports the enemy hand is not read: it changes at a touch the
        # client does not show (``runs``).
        self.foe_hand = [] if runs is not None and self.delay[1] > 0 else list(foe.hand)
        self.show_own_hand(me.hand, me.next_card)

    def show_own_hand(self, hand: Sequence[int], next_card: int) -> None:
        """The player's own hand and next card, which the player always sees.

        ``own_cycle`` is the queue of the player's cards OUTSIDE the hand, next card first: a
        play appends its card (``advance``) and a card arriving in the hand pops the head
        (here). The client refills one empty slot per period, so a played card's slot can hold
        EMPTY_CARD for a while. Through that window the queue holds one card more, and
        positions 6-8 stay what they are. With an instant refill the two happen in the same
        step and the queue keeps four cards, as it always did.
        """
        arrived = [c for c in hand if c != EMPTY_CARD and c not in self.own_hand]
        for _ in arrived:
            if self.own_cycle:
                self.own_cycle.pop(0)
        if self.own_cycle:
            self.own_cycle[0] = next_card
        else:
            self.own_cycle = [next_card]
        short = (DECK_SIZE - HAND_SIZE) - len(self.own_cycle)
        if short > 0:
            self.own_cycle += [EMPTY_CARD] * short
        self.own_hand = list(hand)
        self._note_own_cards()

    def advance(
        self,
        tick: int,
        regular_ticks: int,
        overtime: bool,
        own_plays: Sequence[tuple[int, int]],
        foe_plays: Sequence[tuple[int, int]],
        own_presses: Sequence[tuple[int, int]] = (),
        foe_presses: Sequence[tuple[int, int]] = (),
        producers: tuple[Sequence[Walking], Sequence[Walking]] | None = None,
        own_cycled: Sequence[int] | None = None,
    ) -> None:
        """Move to ``tick`` through the plays made since the last tick, each ``(tick, card)``,
        and the ability presses, each ``(tick, elixir)``: a press is paid from the bar like a
        play and is no play (see ``MatchMemory``). A press given back is a negative one: its
        elixir credited on its tick, capped where the bar is (``observe``'s ``refunds``).

        THE ONE PLACE A PLAY CHANGES THIS MEMORY. ``observe`` reads plays off hand slots
        and dates them all at the previous observation; a caller holding a timed log of
        plays dates each one at its own tick. Both come here, so the counts, the cycle
        and the leak have one set of formulas.

        A play dated inside the interval splits the regeneration at that tick: the bar
        fills up to it, pays, and fills on. Splitting is exact, because regeneration is
        never negative, so clamping at a split point and again at the end gives the same
        bar and the same leak as clamping once. Plays dated at the start of the interval
        therefore cost the single ``ElixirLaw.advance`` call ``observe`` always made.

        A play the counted bar cannot pay is counted in ``unaffordable`` (own, enemy) and
        the bar floors at zero. The engine refuses such a play, so on an engine's own log
        this stays 0; anywhere else it means a missed play or a different elixir law.

        A MIRROR play is charged the card it copies plus its own elixir: its side's last
        play that was not a Mirror, which this memory has seen, since plays are public. A
        Mirror with no earlier play to copy is refused by the engine, so seeing one means a
        play was missed: it is charged its own elixir and ``exact`` goes False.

        ``own_last_play_tick`` becomes ``tick``, the moment the play is SEEN, not the
        moment it was made. That is what ``observe`` has always recorded, and a policy
        trained on it reads ``own_ticks_since_play`` that way.

        ``producers`` is ``observe``'s own, with ``count_income`` on: each side's producers
        standing over this interval (``_income_interval``), whose payouts the bars take in.

        ``own_cycled``, from ``observe`` under a command delay with run reports: the own cards
        that left the hand in this interval, which go to the back of the own queue now, while
        ``own_plays`` (what ran) are only paid. None: the own plays are both.
        """
        clock = (tick, regular_ticks, overtime)
        own_p, foe_p = producers if producers is not None else ((), ())
        self.own_fine, leaked = self._bar(self.own_fine, own_plays, own_presses, 0, *clock, own_p)
        self.foe_fine, _ = self._bar(self.foe_fine, foe_plays, foe_presses, 1, *clock, foe_p)
        self.leak_fine += leaked
        cycled = (
            [card for _, card in sorted(own_plays, key=lambda p: p[0])]
            if own_cycled is None
            else list(own_cycled)
        )
        for card in cycled:
            # To the back of the queue; the head leaves when the next card arrives in the hand
            # (show_own_hand), which may be some ticks later.
            self.own_cycle.append(card)
            self.own_last_card = card
            self.own_last_play_tick = tick
        for _, card in sorted(foe_plays, key=lambda p: p[0]):
            self.foe_seen[card] = True
            self.foe_plays += 1
            self.foe_recent.append(card)
            del self.foe_recent[:-DECK_SIZE]
        self.tick = tick

    def _bar(
        self,
        fine: int,
        plays: Sequence[tuple[int, int]],
        presses: Sequence[tuple[int, int]],
        side: int,
        tick: int,
        regular_ticks: int,
        overtime: bool,
        producers: Sequence[Walking] = (),
    ) -> tuple[int, int]:
        """One bar from ``self.tick`` to ``tick``: (fine units, fine units lost to the cap).

        With ``producers`` the interval is walked tick by tick (``_walk``): a payout's timing
        against the cap decides whether it is paid, held or partly lost."""
        paid = [(when, card, None) for when, card in plays]
        paid += [(when, None, cost) for when, cost in presses]
        for when, _, _ in paid:
            if not self.tick <= when < tick:
                raise ValueError(f"a play at tick {when} is outside [{self.tick}, {tick})")
        if producers:
            return self._walk(fine, paid, side, tick, regular_ticks, overtime, producers)
        at, due, owed, lost = self.tick, 0, 0, 0
        for when, card, cost in sorted(paid, key=lambda p: p[0]):
            if when != at:
                fine, spilled = self.law.advance(fine, due, at, when, regular_ticks, overtime)
                at, due, owed, lost = when, 0, 0, lost + spilled
            amount = self._price(card, side) if card is not None else cost
            due += amount
            # A press given back (a negative amount) is credited after the tick's payments, so
            # it never pays for one.
            owed += max(amount, 0)
            if owed * self.law.scale > fine:
                self.unaffordable[side] += 1
        fine, spilled = self.law.advance(fine, due, at, tick, regular_ticks, overtime)
        return fine, lost + spilled

    def _walk(
        self,
        fine: int,
        paid: Sequence[tuple[int, int | None, int | None]],
        side: int,
        tick: int,
        regular_ticks: int,
        overtime: bool,
        producers: Sequence[Walking],
    ) -> tuple[int, int]:
        """``_bar`` one tick at a time, for a side with producers standing. On each tick the
        plays dated to it are paid, the bar regenerates, and then each producer's timer steps
        (``_produce``), as the engine's ``mana_pass`` runs at the end of the tick's Move.
        Without a payout this is ``_bar``'s bar exactly: regeneration is never negative, so
        clamping every tick is clamping once."""
        law = self.law
        prices: dict[int, list[int]] = {}
        for when, card, cost in sorted(paid, key=lambda p: p[0]):
            price = self._price(card, side) if card is not None else int(cost or 0)
            prices.setdefault(when, []).append(price)
        lost = 0
        for j in range(self.tick, tick):
            due = owed = 0
            for price in prices.get(j, ()):
                due += price
                owed += max(price, 0)  # a credit never pays for the tick's payments
                if owed * law.scale > fine:
                    self.unaffordable[side] += 1
            fine, spilled = law.advance(fine, due, j, j + 1, regular_ticks, overtime)
            lost += spilled
            rate = law.rate_at(j, regular_ticks, overtime)
            for record, fresh, pcts in producers:
                fine, spilled = self._produce(record, fresh, pcts, j, rate, fine)
                lost += spilled
        return fine, lost

    def _produce(
        self,
        record: list[Any],
        fresh: bool,
        pcts: Sequence[int] | None,
        j: int,
        rate: int,
        fine: int,
    ) -> tuple[int, int]:
        """Tick ``j`` of one producer's payout timer (RoyaleSim ``mana_pass``): (bar, lost).

        The timer is loaded with the period when the deploy ends and steps on that tick
        itself, so the first payout is the period's ticks less one after it; a stunned
        producer holds its timer (a stun ``fresh`` in the interval from its second tick,
        ``_income_interval``); the step is ``pcts``' per cent of a tick's, truncated; a payout
        due while the side holds the cap is held, its timer at 0, and paid on the first tick
        below the cap, the timer reloading from there; a payout past the cap fills it and the
        rest is lost."""
        assert self.income is not None
        assert self.income_law is not None
        each, period_ms = self.income[record[2]][:2]
        if j < record[3]:
            return fine, 0
        if self.income_law.stun_pauses and (j < record[5] or (fresh and j > self.tick)):
            return fine, 0
        step = self.income_law.step_ms[rate - 1]
        if pcts is not None:
            step = step * pcts[j - self.tick] // 100
        ms = record[4] - step
        if ms > 0:
            record[4] = ms
            return fine, 0
        cap = self.law.cap_fine
        if fine >= cap:
            record[4] = 0
            return fine, 0
        record[4] = ms + period_ms
        raw = fine + each
        return min(cap, raw), max(0, raw - cap)

    def _income_interval(
        self, state: BattleState, team: int
    ) -> tuple[list[Walking], list[Walking]]:
        """Each side's producers over the interval up to ``state``, [own, enemy] (``Walking``).

        A state shows what acts on its own tick's payout: RoyaleSim counts stuns and buffs down,
        and lands new ones, after the tick's ``mana_pass`` (status.BUFF_EXPIRY_TICK_ALIGNMENT
        = ceil_from_next_tick; under one_tick_short one tick of each is gone by then, ``lead``).
        So the last observation's stun holds the ticks its ``stun_ticks`` cover (``record[5]``),
        and its buffs act while their ms left last. A stun the last observation did not show is
        taken to land in the interval's first tick and act from its second: the states cannot
        date it better, and observed every tick that is when it acts. A buff it did not show is
        dated from its ms left where the card table pins it (``_landed``), and otherwise taken
        to land in the interval's first tick too."""
        assert self.income_law is not None
        here = {e.uid: e for e in state.entities}
        lead = self.income_law.lead
        sides: tuple[list[Walking], list[Walking]] = ([], [])
        for record in sorted(self.producers, key=lambda r: r[0]):
            e = here.get(record[0])
            s = e.stun_ticks if e is not None else 0
            fresh = s > 0 and state.tick + s - lead > record[5]
            pcts = self._spawn_pcts(record, e, state.tick)
            sides[0 if record[1] == team else 1].append((record, fresh, pcts))
        return sides

    def _spawn_pcts(self, record: list[Any], e: EntityState | None, tick: int) -> list[int] | None:
        """A producer's timer's per cent of a step on each tick up to ``tick``, from the buffs
        the last observation showed on it (``record[6]``), each acting while its ms left last,
        and those ``e`` (the producer as ``tick`` shows it, None when it is gone) shows that they
        do not explain, each from the tick ``_landed`` dates. None when no buff on it moves the
        step, or under economy.PRODUCTION_SPAWN_SPEED = tick_ms."""
        law = self.income_law
        assert law is not None
        if law.spawn_speed is None:
            return None
        then = record[6] if len(record) > 6 else []
        now = [] if e is None else e.buffs
        if not then and not now:
            return None
        dt, lead, n = self.law.tick_ms, law.lead, tick - self.tick
        times = dict(law.buff_times or ())
        # A buff the last observation showed, counted down to ``tick``, is the same buff; any
        # other one ``tick`` shows landed (or was renewed) in between: (name, first tick it acts).
        left = [(name, ms - dt * n) for name, ms in then]
        fresh: list[tuple[str, int]] = []
        for name, ms in now:
            if (name, ms) in left:
                left.remove((name, ms))
            else:
                fresh.append((name, self._landed(times.get(name, ()), ms, n)))
        column = dict(law.spawn_speed)
        if all(column.get(name) == 0 for name in {name for name, _ in then + fresh}):
            return None
        out = []
        for k in range(n):
            names = {name for name, ms in then if ms - dt * (k + lead) > 0}
            names |= {name for name, first in fresh if k >= first}
            columns = [column.get(name) for name in names]
            if None in columns:
                self.exact = False  # a buff the card table does not give: not followed
            out.append(spawn_speed_pct([c for c in columns if c is not None]))
        return out

    def _landed(self, times: Sequence[tuple[int, bool]], ms: int, n: int) -> int:
        """The first tick of an ``n``-tick interval (0 its first) on which a buff that its last
        state is the first to show, with ``ms`` left, acts. A buff hung for ``t`` ms shows ``t``
        on the first state after it lands, the tick it first acts on, and ``tick_ms`` less on
        each state after (RoyaleSim lands it after the tick's payouts, either countdown), so it
        first acted ``(t - ms) / tick_ms`` ticks before the last. Dated so where just one of the
        times the card table hangs its kind for (``RustEngine.buff_times``) puts that inside
        the interval, and every record that hangs it for that time hangs it once: a shot, a
        flight, an area that hits once. Otherwise, an area that hangs it again every HitSpeed (a
        Rage, whose ms left dates only its last hit), two times that fit or none, it is taken to
        land in the interval's first tick and act from its second, which is when it acts when
        observed every tick and early by the rest of the interval when it is not."""
        dt = self.law.tick_ms
        fits = [
            (t, once) for t, once in times if (t - ms) % dt == 0 and 0 <= (t - ms) // dt < n
        ]
        if len(fits) == 1 and fits[0][1]:
            return n - (fits[0][0] - ms) // dt
        return 1

    def _income_settle(self, state: BattleState, team: int) -> None:
        """After an interval: pay the deaths ``state`` shows (a payer of the last observation
        gone from it), then follow the producers and payers that stand now: a new producer's
        timer starts when its deploy ends, and a stun it shows holds it to the stun's end."""
        assert self.income is not None
        here = {e.uid: e for e in state.entities}
        cap = self.law.cap_fine
        for uid, owner, unit_type in self.payers:
            if uid in here:
                continue
            _, _, own, other = self.income[unit_type]
            for paid_team, amount in ((owner, own), (1 - owner, other)):
                if not amount:
                    continue
                if paid_team == team:
                    raw = self.own_fine + amount
                    self.own_fine = min(cap, raw)
                    self.leak_fine += max(0, raw - cap)
                else:
                    self.foe_fine = min(cap, self.foe_fine + amount)
        assert self.income_law is not None
        lead = self.income_law.lead
        buffed = self.income_law.spawn_speed is not None
        kept = []
        for record in self.producers:
            e = here.get(record[0])
            if e is None:
                continue
            # The first tick its stun no longer holds it (``_income_interval``).
            record[5] = state.tick + e.stun_ticks - lead if e.stun_ticks > 0 else 0
            if buffed:
                record[6:] = [[[name, ms] for name, ms in e.buffs]]
            kept.append(record)
        known = {record[0] for record in kept}
        for e in state.entities:
            row = self.income.get(e.unit_type)
            if row is None or not row[0] or e.uid in known:
                continue
            first = state.tick + e.deploy_ticks - 1 if e.deploy_ticks > 0 else state.tick
            held = state.tick + e.stun_ticks - lead if e.stun_ticks > 0 else 0
            record = [e.uid, e.team, e.unit_type, first, row[1], held]
            if buffed:
                record.append([[name, ms] for name, ms in e.buffs])
            kept.append(record)
        self.producers = kept
        self.payers = [
            [e.uid, e.team, e.unit_type]
            for e in state.entities
            if e.unit_type in self.income and any(self.income[e.unit_type][2:])
        ]

    def _price(self, card: int, side: int) -> int:
        """What a play of ``card`` by ``side`` (0 own, 1 enemy) cost, and the copy target it
        leaves: a Mirror costs its side's last non-Mirror play plus its own and changes
        nothing; any other card costs its elixir and becomes that side's last play."""
        if not self.is_mirror[card]:
            self.last_play[side] = card
            return self.cost[card]
        copied = self.last_play[side]
        if copied == EMPTY_CARD:
            self.exact = False
            return self.cost[card]
        return self.cost[copied] + self.cost[card]

    def _note_own_cards(self) -> None:
        for c in (*self.own_hand, *self.own_cycle):
            if c != EMPTY_CARD:
                self.own_deck[c] = True

    # -- what the vector reads ----------------------------------------------

    def enemy_elixir_milli(self) -> int:
        """The opponent's bar, counted. Exact while ``exact``; an estimate after."""
        return self.law.to_milli(self.foe_fine)

    def own_elixir_milli(self) -> int:
        """The same count for the player's own bar; only the law's tests read it."""
        return self.law.to_milli(self.own_fine)

    def leaked_elixir(self) -> float:
        return self.leak_fine / self.law.scale

    def ticks_since_own_play(self, tick: int) -> int:
        if self.own_last_play_tick < 0:
            return tick
        return tick - self.own_last_play_tick

    def enemy_possible_hand(self) -> np.ndarray:
        """Cards that could be in the enemy hand right now, by the cycle rule.

        A card the opponent played goes to the back of their 8-card cycle, so it
        cannot be in hand again until four more plays have happened: the last four
        cards they played are exactly the four behind their hand, and everything
        else is possible. "Everything else" is the whole catalogue until eight
        distinct cards have been seen, at which point the deck is known and the
        answer narrows to it. While a played card's slot waits for its refill, the
        card about to arrive is counted possible a step early: still a superset.
        """
        known = int(self.foe_seen.sum())
        out = self.foe_seen.copy() if known >= DECK_SIZE else np.ones(self.num_cards, dtype=bool)
        for card in self.foe_recent[-(DECK_SIZE - HAND_SIZE) :]:
            out[card] = False
        return out

    def enemy_queue(self) -> list[int]:
        """The enemy's cycle positions 5..8, the next card first, EMPTY_CARD where not deduced.

        A played card goes to the back of the cycle, so the cards behind the enemy hand are its
        last plays: after four plays the next card is the fourth most recent, as a player who
        watched them knows. While played slots wait for their refill (one per refill period,
        a public rule of the clock), that many more cards are behind the hand and the queue
        reaches that much further back. A position no play has reached yet holds a card the
        enemy has not shown: not deduced. Nothing is deduced once the memory is not ``exact``:
        a missed play would shift every position.
        """
        unknown = [EMPTY_CARD] * (DECK_SIZE - HAND_SIZE)
        if not self.exact:
            return unknown
        behind = (DECK_SIZE - HAND_SIZE) + sum(1 for c in self.foe_hand if c == EMPTY_CARD)
        known = self.foe_recent[-behind:] if self.foe_recent else []
        outside = [EMPTY_CARD] * (behind - len(known)) + known
        return outside[: DECK_SIZE - HAND_SIZE]


class MatchClock(NamedTuple):
    """Where a match is in time: everything the ``clock`` and ``elixir_rate`` fields read."""

    tick: int
    regular_ticks: int
    overtime_ticks: int
    overtime: bool
    elixir_rate: int  # 1, 2 or 3

    @classmethod
    def of(cls, state: BattleState) -> MatchClock:
        """The clock an engine reports."""
        return cls(
            state.tick, state.regular_ticks, state.overtime_ticks, state.overtime, state.elixir_rate
        )

    @classmethod
    def at(cls, tick: int, calibration: Calibration | None = None) -> MatchClock:
        """The clock of a match still running at ``tick``, from the rules alone.

        A match decided at the end of regulation has no later ticks, so one still running
        there is in overtime. The rate is ``ElixirLaw.rate_at``. Both rules are checked
        against MockEngine and RustEngine, tick by tick, in tests/test_fair_fields.py.
        """
        cal = calibration if calibration is not None else default_calibration()
        law = default_elixir_law() if calibration is None else ElixirLaw.load(cal)
        tick_ms = cal.int("time.TICK_MS")
        regular = -(-cal.int("match.REGULAR_TIME_S") * 1000 // tick_ms)
        overtime_ticks = -(-cal.int("match.OVERTIME_S") * 1000 // tick_ms)
        overtime = tick >= regular
        return cls(tick, regular, overtime_ticks, overtime, law.rate_at(tick, regular, overtime))


#: The fair vector fields that need no board, in vector order. ``fair_fields`` writes them.
FAIR_FIELDS = (
    "own_elixir",
    "enemy_elixir",
    "own_hand_cards",
    "own_hand_cost",
    "own_hand_affordable",
    "own_hand_pending",
    "own_pending_cost",
    "own_next_card",
    "own_cycle_6_8",
    "own_deck",
    "own_last_card",
    "own_ticks_since_play",
    "own_elixir_leaked",
    "enemy_cards_seen",
    "enemy_possible_hand",
    "enemy_plays",
    "clock",
    "elixir_rate",
)
#: The four fair fields the board decides. Only ``build_vector`` writes them.
BOARD_FIELDS = ("own_tower_hp", "enemy_tower_hp", "crowns", "king_active")


def fair_fields(
    memory: MatchMemory,
    clock: MatchClock,
    hand: Sequence[int],
    next_card: int,
    own_elixir_milli: int,
    cards: Sequence[CardInfo],
    max_mana: int,
    *,
    enemy_elixir_milli: int | None = None,
    enemy_last_card: bool = False,
    hand_costs: Sequence[int] | None = None,
    own_pending: Sequence[Sequence[int]] = (),
    evolutions: bool = False,
    evolution_progress: bool = False,
    own_evo: Sequence[Sequence[int]] = (),
) -> dict[str, np.ndarray]:
    """Every fair vector field but the board's four, by name, from what a player sees.

    THE CONTRACT. These are the exact numbers ``build_vector`` puts in the env's vector:
    it calls this function for them. So anything that can keep a ``MatchMemory`` without
    an engine -- dated plays through ``MatchMemory.advance`` -- gets the env's fields
    without building a state. The player supplies what a player sees anyway: the own
    hand, the next card, the own bar, and the clock (``MatchClock.of`` a state, or
    ``MatchClock.at`` a tick). ``memory`` must already have been moved to ``clock.tick``.

    ``enemy_elixir_milli`` is the true enemy bar for ``Reveal.enemy_elixir`` only; left
    at None, the field is the memory's count, which is the fair one.

    ``hand_costs`` is what each own hand slot costs right now (``PlayerState.hand_costs``:
    a Mirror costs the card it copies plus its own one, -1 when there is nothing to copy).
    Left at None, each slot is priced at its card's listed elixir, exactly as before it
    existed. A price p >= 0 is written p / MAX_MANA and is affordable when the own bar
    holds p; p < 0 keeps the listed elixir and is never affordable. The env passes the
    engine's prices; RoyaleImitate rebuilds the same ones from its log (from its cc78f2f).

    ``own_pending`` is the player's OWN commands accepted and not run yet, under a command
    delay (``PlayerState.pending``: [kind, what, x, y, ticks_left, cost] rows). A player
    knows its own taps, so it is fair: a hand slot whose card has a play waiting is flagged
    and not affordable (under match.DELAYED_PLAY_HAND = client16635_cycles_at_touch the card
    has left the hand at its touch, so none is), and the bar a new play is paid from is the own
    bar less the waiting
    cost, as the engine accepts. The own bar itself stays unspent until a command runs, as
    the client's does. The enemy's waiting commands are never an input: the client shows
    an opponent's play only when it runs, and so does the enemy count.

    ``own_evo`` is the player's OWN evolution counters (``PlayerState.evo``: [card_id,
    plays, next play evolved, cycle length] rows, one per evolved deck card), read only
    with ``evolutions``. The client shows the charge on a player's own cards, so it is
    fair; the enemy's is not shown, and nothing takes it. ``evolution_progress`` needs
    the cycle length, the fourth column, and refuses rows without it.

    Keys are ``FAIR_FIELDS`` in order, then ``enemy_last_card`` and the evolution fields
    when asked for. Each array is float32 and already clipped to [0, 1], as in the
    vector. They are views of one buffer, laid out in that order.
    """
    off, width = _fair_slots(len(cards), enemy_last_card, evolutions, evolution_progress)
    buf = np.zeros(width, dtype=np.float32)
    _write_fair(
        buf, off, memory, clock, hand, next_card, own_elixir_milli, cards, max_mana,
        enemy_elixir_milli, enemy_last_card, hand_costs, own_pending,
        own_evo if evolutions else None, evolution_progress,
    )
    np.clip(buf, 0.0, 1.0, out=buf)
    return {k: buf[s] for k, s in off.items()}


def _write_fair(
    out: np.ndarray,
    off: dict[str, slice],
    memory: MatchMemory,
    clock: MatchClock,
    hand: Sequence[int],
    next_card: int,
    own_elixir_milli: int,
    cards: Sequence[CardInfo],
    max_mana: int,
    enemy_elixir_milli: int | None,
    enemy_last_card: bool,
    hand_costs: Sequence[int] | None = None,
    own_pending: Sequence[Sequence[int]] = (),
    own_evo: Sequence[Sequence[int]] | None = None,
    evolution_progress: bool = False,
) -> None:
    """Write every fair field but the board's four into ``out`` at ``off``, NOT clipped.

    The one set of formulas behind ``fair_fields`` and ``build_vector``. Every field is
    computed as it was when each was an array of its own: the same Python arithmetic,
    rounded to float32 as it is stored. The caller clips once, after. The old path also
    clipped after rounding to float32, and rounding is monotone with 0 and 1 exact, so the
    bytes are the same. tests/test_vector_writer.py holds that against a frozen copy of
    the old path.

    WHY IT WRITES INTO ONE BUFFER. Building the vector used to make about twenty small
    arrays per seat per step, clip each, concatenate them and clip again, and that was
    the largest single cost of building an observation.
    """
    num_cards = len(cards)
    onehot = num_cards + 1
    full = 1000 * max_mana
    foe_milli = memory.enemy_elixir_milli() if enemy_elixir_milli is None else enemy_elixir_milli
    held = sum(int(row[5]) for row in own_pending)
    waiting = {int(row[1]) for row in own_pending if int(row[0]) == 0}
    flags = out[off["own_hand_pending"]]
    for i, c in enumerate(hand):
        flags[i] = 1.0 if c != EMPTY_CARD and c in waiting else 0.0
    out[off["own_pending_cost"]] = held / max_mana
    _write_hand(
        out[off["own_hand_cards"]], out[off["own_hand_cost"]], out[off["own_hand_affordable"]],
        hand, cards, own_elixir_milli - 1000 * held, num_cards, max_mana, hand_costs,
    )
    if waiting:
        out[off["own_hand_affordable"]] *= 1.0 - flags
    cycle = out[off["own_cycle_6_8"]].reshape(DECK_SIZE - HAND_SIZE - 1, onehot)
    for i, card in enumerate(memory.own_cycle[1 : DECK_SIZE - HAND_SIZE]):
        cycle[i, num_cards if card == EMPTY_CARD else card] = 1
    reg_left = max(0, clock.regular_ticks - clock.tick) / max(1, clock.regular_ticks)
    ot_left = 0.0
    if clock.overtime:
        ot_end = clock.regular_ticks + clock.overtime_ticks
        ot_left = max(0, ot_end - clock.tick) / max(1, clock.overtime_ticks)
    out[off["own_elixir"]] = own_elixir_milli / full
    out[off["enemy_elixir"]] = foe_milli / full
    _put_one(out[off["own_next_card"]], next_card, num_cards)
    out[off["own_deck"]] = memory.own_deck
    _put_one(out[off["own_last_card"]], memory.own_last_card, num_cards)
    out[off["own_ticks_since_play"]] = min(
        1.0, memory.ticks_since_own_play(clock.tick) / PLAY_GAP_TICKS
    )
    out[off["own_elixir_leaked"]] = min(1.0, memory.leaked_elixir() / LEAK_SCALE)
    out[off["enemy_cards_seen"]] = memory.foe_seen
    out[off["enemy_possible_hand"]] = memory.enemy_possible_hand()
    out[off["enemy_plays"]] = min(1.0, memory.foe_plays / PLAYS_SCALE)
    out[off["clock"]] = (reg_left, float(clock.overtime), ot_left)
    out[off["elixir_rate"]] = tuple(float(clock.elixir_rate == r) for r in (1, 2, 3))
    if enemy_last_card:
        # The newest entry of the cycle memory the vector already uses for
        # enemy_possible_hand, so it is derived from tested state, not kept twice.
        last = memory.foe_recent[-1] if memory.foe_recent else EMPTY_CARD
        _put_one(out[off["enemy_last_card"]], last, num_cards)
    if own_evo is not None:
        _write_evolutions(out, off, hand, next_card, own_evo, evolution_progress)


def _write_evolutions(
    out: np.ndarray,
    off: dict[str, slice],
    hand: Sequence[int],
    next_card: int,
    own_evo: Sequence[Sequence[int]],
    progress: bool,
) -> None:
    """The own evolution fields, from the own counters only. Module-level for plants."""
    rows = {int(r[0]): r for r in own_evo}
    evolved = out[off["own_hand_evolved"]]
    for i, c in enumerate(hand):
        row = rows.get(int(c)) if c != EMPTY_CARD else None
        evolved[i] = 1.0 if row is not None and int(row[2]) else 0.0
    row = rows.get(int(next_card)) if next_card != EMPTY_CARD else None
    out[off["own_next_evolved"]] = 1.0 if row is not None and int(row[2]) else 0.0
    if not progress:
        return
    bar = out[off["own_hand_evo_progress"]]
    for i, c in enumerate(hand):
        row = rows.get(int(c)) if c != EMPTY_CARD else None
        if row is None:
            bar[i] = 0.0
            continue
        if len(row) < 4 or int(row[3]) < 1:
            raise ValueError(
                f"evolution_progress needs each evolution counter's cycle length, the fourth "
                f"column of PlayerState.evo, and this engine's row for card {int(row[0])} is "
                f"{list(row)}. An engine from before that column cannot drive it; leave "
                "evolution_progress off, or update the engine."
            )
        bar[i] = min(1.0, int(row[1]) / int(row[3]))


@lru_cache(maxsize=64)
def _fair_slots(
    num_cards: int,
    enemy_last_card: bool,
    evolutions: bool = False,
    evolution_progress: bool = False,
) -> tuple[dict[str, slice], int]:
    """Where ``fair_fields`` puts each field in its own buffer, and the buffer's width.

    ``FAIR_FIELDS`` in order, then ``enemy_last_card`` and the evolution fields when
    asked for, packed, at the sizes ``vector_layout`` gives them. Cached and read-only.
    """
    layout = vector_layout(num_cards, None, enemy_last_card, evolutions, evolution_progress)
    size = {f.key: f.size for f in layout}
    extra = [
        *(("enemy_last_card",) if enemy_last_card else ()),
        *(("own_hand_evolved", "own_next_evolved") if evolutions else ()),
        *(("own_hand_evo_progress",) if evolution_progress else ()),
    ]
    off: dict[str, slice] = {}
    at = 0
    for key in (*FAIR_FIELDS, *extra):
        off[key] = slice(at, at + size[key])
        at += size[key]
    return off, at


@lru_cache(maxsize=64)
def _vector_slots(
    num_cards: int,
    reveal: Reveal,
    enemy_last_card: bool,
    evolutions: bool = False,
    evolution_progress: bool = False,
    card_status: bool = False,
    button_slots: int = 0,
    enemy_queue: bool = False,
    button_pending: int = 0,
    waiting_plays: bool = False,
    enemy_card_cycle: bool = False,
) -> tuple[dict[str, slice], int]:
    """``vector_offsets`` and the vector's width, cached and read-only.

    The layout is a function of these alone, and ``vector_layout`` is the one
    definition of it.
    """
    flags = (
        enemy_last_card, evolutions, evolution_progress, card_status, button_slots, enemy_queue,
        button_pending, waiting_plays, enemy_card_cycle,
    )
    off = vector_offsets(num_cards, reveal, *flags)
    return off, sum(f.size for f in vector_layout(num_cards, reveal, *flags))


def build_vector(
    state: BattleState,
    team: int,
    cards: list[CardInfo],
    max_mana: int,
    reveal: Reveal,
    memory: MatchMemory,
    enemy_last_card: bool = False,
    evolutions: bool = False,
    evolution_progress: bool = False,
    card_status: bool = False,
    enemy_forms: EnemyForms | None = None,
    button_slots: int = 0,
    enemy_queue: bool = False,
    button_pending: int = 0,
    waiting_plays: bool = False,
    enemy_card_cycle: bool = False,
    arena: Arena | None = None,
) -> np.ndarray:
    """The flat vector of ``vector_layout``. ``memory`` must already have seen ``state``.
    ``waiting_plays`` needs ``arena``, for the own-frame taps.

    ``card_status`` needs ``enemy_forms``, the seat's ``EnemyForms``, already moved to
    ``state``.

    The fields a player's own view decides are ``fair_fields``' (both write them through
    ``_write_fair``); this adds the four the board decides and any reveal, each at its
    ``vector_layout`` slot in one float32 buffer, and clips once.
    """
    me, foe = state.players[team], state.players[1 - team]
    num_cards = len(cards)
    off, width = _vector_slots(
        num_cards, reveal, enemy_last_card, evolutions, evolution_progress, card_status,
        button_slots, enemy_queue, button_pending, waiting_plays, enemy_card_cycle,
    )
    vec = np.zeros(width, dtype=np.float32)
    # Each own slot priced as the engine prices it (a Mirror: its copy plus one), where the
    # engine states the prices. RoyaleImitate passes the same prices rebuilt from its log
    # (RoyaleImitate cc78f2f, checked against these at every step), so the two agree.
    _write_fair(
        vec, off, memory, MatchClock.of(state), me.hand, me.next_card, me.elixir_milli,
        cards, max_mana, foe.elixir_milli if reveal.enemy_elixir else None, enemy_last_card,
        me.hand_costs if len(me.hand_costs) == HAND_SIZE else None, me.pending,
        me.evo if evolutions else None, evolution_progress,
    )
    vec[off["own_tower_hp"]] = [me.tower_hp[s] / max(1, me.tower_max_hp[s]) for s in TowerSlot]
    vec[off["enemy_tower_hp"]] = [
        foe.tower_hp[s] / max(1, foe.tower_max_hp[s]) for s in TowerSlot
    ]
    vec[off["crowns"]] = (me.crowns / 3.0, foe.crowns / 3.0)
    vec[off["king_active"]] = (float(me.king_active), float(foe.king_active))
    if reveal.enemy_hand:
        # Cost and affordability are worked out and dropped, as they always were: the
        # reveal carries the card one-hots only.
        _write_hand(
            vec[off["enemy_hand_cards"]], np.zeros(HAND_SIZE, dtype=np.float32),
            np.zeros(HAND_SIZE, dtype=np.float32), foe.hand, cards, foe.elixir_milli,
            num_cards, max_mana,
        )
    if reveal.enemy_next_card:
        _put_one(vec[off["enemy_next_card"]], foe.next_card, num_cards)
    if card_status:
        if enemy_forms is None:
            raise ValueError("card_status needs the seat's EnemyForms (enemy_forms=)")
        _write_card_status(vec, off, me, foe, cards, enemy_forms)
    if button_slots:
        _write_button_index(vec, off, me, num_cards, button_slots)
    if enemy_queue:
        queue = vec[off["enemy_queue_5_8"]].reshape(DECK_SIZE - HAND_SIZE, num_cards + 1)
        for row, card in zip(queue, memory.enemy_queue(), strict=True):
            _put_one(row, card, num_cards)
    if button_pending:
        flags = vec[off["own_button_pending"]]
        for row in me.pending:
            k = int(row[1]) - HAND_SIZE
            if int(row[0]) == 1 and 0 <= k < button_pending:
                flags[k] = 1.0
    if waiting_plays:
        if arena is None:
            raise ValueError("own_waiting_plays needs the arena (build_vector(..., arena=))")
        plays = sorted(
            (int(r[4]), int(r[1]), int(r[2]), int(r[3]), int(r[5]))
            for r in me.pending
            if int(r[0]) == 0
        )
        slots = vec[off["own_waiting_plays"]].reshape(WAITING_PLAYS, 5)
        for slot, (ticks, _card, x, y, cost) in zip(slots, plays[:WAITING_PLAYS], strict=False):
            ox, oy = to_own(arena, team, x, y)
            slot[:] = (
                1.0, ox / arena.width, oy / arena.height,
                min(1.0, ticks / WAIT_TICKS_SCALE), cost / max_mana,
            )
    if enemy_card_cycle:
        cycle = vec[off["enemy_card_cycle"]].reshape(2, num_cards)
        for q, card in enumerate(memory.enemy_queue()):
            if card != EMPTY_CARD:
                cycle[0, card] = (q + 1) / HAND_SIZE
        recent = memory.foe_recent
        for card in np.flatnonzero(memory.foe_seen):
            cycle[1, card] = 1.0  # seen, but before the last DECK_SIZE plays
        for i, card in enumerate(recent):  # a later play of a card overwrites an earlier one
            cycle[1, card] = (len(recent) - i) / DECK_SIZE
    if reveal.enemy_deck:
        deck = vec[off["enemy_deck"]]
        for c in (*foe.hand, foe.next_card):
            if c != EMPTY_CARD:
                deck[c] = 1
        deck[memory.foe_seen] = 1
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec


class EnemyForms:
    """What a player counts about the enemy's evolutions and heroes, from the plays it sees.

    Per enemy card: whether it has been played in its evolution form or its hero form, and
    its BASIC plays since its last evolved play (the engine's own counter, ``PlayerState.evo``'s
    second column, counted from outside). A play's form is the form of the units it puts down:
    each step, the enemy units new this step are matched by card id to the plays the memory
    saw this step (``MatchMemory.foe_recent``). A play that puts down no unit (a spell) counts
    as basic. ``see`` must follow ``MatchMemory.observe`` on the same state.

    A MIRROR's copy reports the card it copied (its units' card id is the copied card's), so a
    Mirror play's form is read off the units of the card it copies: its side's last play that
    was not a Mirror. Where the Mirror takes an evolution slot (Mirror Evolution, the Mirror's
    evo_cycle 2: royalesim 0.1.61's November 16.635 table, and the 17.456 table), its charged
    play puts down the copied card's evolution, and the charge is spent whether or not that card
    has one. A Mirror play is read as evolved only where it can be charged, its count of plays
    at its cycle, so an evolved unit of the copied card that an earlier evolved play spawns on
    the Mirror's step (an Evo Skeletons' copy) does not count; once the Mirror has shown an
    evolved copy, the count decides, as for any card. A Mirror play never moves the copied
    card's own count (a charged Mirror plays the evolution of a card from any slot). Its units
    still carry that card's id, so an evolved copy's units, or units they spawn, that are new on
    a step where the enemy plays that card itself make that play read as evolved, as an earlier
    evolved play's summons do before the card has shown its evolution. Such units can come well
    after the copy: an Evo Skeletons copy's own copies, an Evo Skeleton Army copy's spectral
    Skeletons, an Evo Royal Ghost copy's summons, an Evo Battle Ram copy's Barbarians, an Evo
    Wall Breaker copy's minis, an Evo Goblin Cage copy's Brawler, an Evo Goblin Drill copy's
    surfaced Drill, an Evo Goblin Barrel copy's decoys, and an Evo Lumberjack copy's ghost, which
    appears 12 ticks after the evolved Lumberjack dies. The reader does not skip these later
    units, because an evolved play whose own unit dies inside a long step can leave only such a
    unit (its ghost) on the step it was played.
    """

    def __init__(
        self,
        num_cards: int,
        champions: frozenset[int] = frozenset(),
        cycles: tuple[int, ...] = (),
    ) -> None:
        self.num_cards = num_cards
        # Each card's evolution cycle (CardInfo.evo_cycle; 0 for none). Once a card has shown its
        # evolution, its plays' forms follow from the count, not from the units seen (``see``).
        self.cycles = cycles
        # Champion cards (CardInfo.champion): never a hero play, though royalesim up to 0.1.19
        # sets STATUS_HERO on a champion's unit (``hero_channels`` skips them the same way).
        self.champions = champions
        self.reset()

    def reset(self) -> None:
        n = self.num_cards
        self.seen_evolved = np.zeros(n, dtype=bool)
        self.seen_hero = np.zeros(n, dtype=bool)
        self.basic_since = np.zeros(n, dtype=np.int64)
        self.uids: set[int] = set()
        self.plays = 0
        self.tick = -1

    def seed(self, state: BattleState, team: int, memory: MatchMemory) -> None:
        """Start of a match, beside ``MatchMemory.seed``: the units on the board are not plays."""
        self.reset()
        self.uids = {e.uid for e in state.entities if e.team != team}
        self.plays = memory.foe_plays
        self.tick = state.tick

    def see(self, state: BattleState, team: int, memory: MatchMemory) -> None:
        if state.tick == self.tick:
            return
        if self.tick < 0 or state.tick < self.tick:
            self.seed(state, team, memory)
            return
        self.tick = state.tick
        new: dict[int, tuple[bool, bool]] = {}
        for e in state.entities:
            if e.team == team or e.uid in self.uids:
                continue
            self.uids.add(e.uid)
            if e.kind in TOWER_KINDS:
                continue
            status = status_of(e)
            if status is None:
                raise ValueError(
                    "card_status=True, but this engine does not report which units are evolved "
                    f"or heroes (entity uid {e.uid} has no status_flags), so the enemy's forms "
                    "cannot be counted. Use an engine that reports them, such as RustEngine."
                )
            evolved, hero = new.get(e.card_id, (False, False))
            new[e.card_id] = (
                evolved or bool(status & STATUS_EVOLVED),
                hero or (bool(status & STATUS_HERO) and e.card_id not in self.champions),
            )
        played = memory.foe_plays - self.plays
        self.plays = memory.foe_plays
        start = max(0, len(memory.foe_recent) - played)
        recent = memory.foe_recent[start:]
        # What a Mirror copies: its side's last play that was not a Mirror (``MatchMemory._price``
        # follows the same plays in the same order). A Mirror cannot follow a Mirror, so the
        # recent plays before this step hold it whenever there is one.
        last = next((c for c in reversed(memory.foe_recent[:start]) if not memory.is_mirror[c]),
                    EMPTY_CARD)
        for card in recent:
            cycle = self.cycles[card] if card < len(self.cycles) else 0
            if memory.is_mirror[card]:
                # Its copy's units report the copied card. Evolved only where the play can be
                # charged, so a unit an earlier evolved play spawns does not count; a copy of a
                # hero play is the Mirror's play, not a hero of the Mirror's.
                evolved = (
                    cycle > 0
                    and self.basic_since[card] >= cycle
                    and last != EMPTY_CARD
                    and new.get(last, (False, False))[0]
                )
                hero = False
            else:
                evolved, hero = new.get(card, (False, False))
                last = card
            if self.seen_evolved[card] and cycle > 0:
                # Its evolution is known, so the count decides, by the engine's own rule: the
                # next play is evolved exactly when ``cycle`` basic plays have passed since the
                # last evolved one. A unit of an EARLIER evolved play that appears on this play's
                # step (an Evo Wall Breaker's mini, an Evo Royal Ghost's summon) then cannot
                # make a basic play read as evolved.
                evolved = self.basic_since[card] >= cycle
            if hero:
                self.seen_hero[card] = True
            if evolved:
                self.seen_evolved[card] = True
                self.basic_since[card] = 0
            else:
                self.basic_since[card] += 1


def _write_button_index(
    out: np.ndarray, off: dict[str, slice], me: PlayerState, num_cards: int, k: int
) -> None:
    """The ``button_index`` fields: own button i's card (one-hot, ``num_cards`` = no button),
    available, spent and cooldown, for i < ``k``. Module-level so a test can plant a defect."""
    cards = out[off["own_button_cards"]].reshape(k, num_cards + 1)
    available = out[off["own_button_available_by_index"]]
    spent = out[off["own_button_spent_by_index"]]
    cooldown = out[off["own_button_cooldown_by_index"]]
    for i in range(k):
        if i >= len(me.abilities):
            cards[i, num_cards] = 1.0
            continue
        row = ability_row(me.abilities[i])
        if row.card_id == EMPTY_CARD:
            raise ValueError(
                "button_index names each button's card (PlayerState.abilities' fourth column), "
                f"and this engine's row for button {i} does not: {list(me.abilities[i])}"
            )
        cards[i, row.card_id] = 1.0
        available[i] = float(bool(row.available))
        spent[i] = float(bool(row.spent))
        cooldown[i] = min(1.0, max(0, row.cooldown_ticks) / COOLDOWN_SCALE)


def _write_card_status(
    out: np.ndarray,
    off: dict[str, slice],
    me: PlayerState,
    foe: PlayerState,
    cards: Sequence[CardInfo],
    forms: EnemyForms,
) -> None:
    """The ``card_status`` fields. Module-level so a test can plant a defect in it."""
    if not me.deck:
        raise ValueError(
            "card_status=True, but this engine does not report the deck (PlayerState.deck): "
            "a battle restored with load_state on an engine before royalesim 0.1.9 has none. "
            "Reset the battle, or use an engine that reports it."
        )
    deck_forms = dict(zip(me.deck, me.forms or [0] * len(me.deck), strict=True))
    deck_all, deck_evo, deck_hero = (out[off[k]] for k in ("own_deck_all", "own_deck_evo",
                                                           "own_deck_hero"))
    for card, form in deck_forms.items():
        deck_all[card] = 1.0
        deck_evo[card] = float(form == 1)
        deck_hero[card] = float(form == 2)
    hand_evo, hand_hero = out[off["own_hand_evo"]], out[off["own_hand_hero"]]
    for i, card in enumerate(me.hand):
        form = deck_forms.get(card, 0) if card != EMPTY_CARD else 0
        hand_evo[i] = float(form == 1)
        hand_hero[i] = float(form == 2)
    form = deck_forms.get(me.next_card, 0) if me.next_card != EMPTY_CARD else 0
    out[off["own_next_form"]] = (float(form == 1), float(form == 2))
    progress, nxt = out[off["own_evo_progress"]], out[off["own_evo_next"]]
    for row in me.evo:
        card = int(row[0])
        if len(row) < 4 or int(row[3]) < 1:
            raise ValueError(
                f"card_status needs each evolution counter's cycle length, the fourth column of "
                f"PlayerState.evo, and this engine's row for card {card} is {list(row)}"
            )
        progress[card] = min(1.0, int(row[1]) / int(row[3]))
        nxt[card] = float(bool(int(row[2])))
    button, available, spent, cooldown = (
        out[off[k]] for k in ("own_button", "own_button_available", "own_button_spent",
                              "own_button_cooldown")
    )
    for row in map(ability_row, me.abilities):
        if row.card_id == EMPTY_CARD:
            raise ValueError(
                "card_status needs each ability button's card (PlayerState.abilities' fourth "
                "column), and this engine's rows do not name it"
            )
        button[row.card_id] = 1.0
        available[row.card_id] = float(bool(row.available))
        spent[row.card_id] = float(bool(row.spent))
        cooldown[row.card_id] = min(1.0, max(0, row.cooldown_ticks) / COOLDOWN_SCALE)
    out[off["enemy_seen_evolved"]] = forms.seen_evolved
    out[off["enemy_seen_hero"]] = forms.seen_hero
    eprog, enext = out[off["enemy_evo_progress"]], out[off["enemy_evo_next"]]
    since = forms.basic_since
    for card in np.flatnonzero(since).tolist():
        cycle = cards[card].evo_cycle or 0
        if cycle > 0:
            # As Python ints: the same float64 quotient numpy's int64 scalars gave, at a tenth
            # of the cost.
            count = int(since[card])
            eprog[card] = min(1.0, count / cycle)
            enext[card] = float(count >= cycle)
    espent, ecool = out[off["enemy_button_spent"]], out[off["enemy_button_cooldown"]]
    for row in map(ability_row, foe.abilities):
        if row.card_id == EMPTY_CARD:
            continue  # an engine before the champion columns: nothing to index it by
        espent[row.card_id] = float(bool(row.spent))
        ecool[row.card_id] = min(1.0, max(0, row.cooldown_ticks) / COOLDOWN_SCALE)


class Variability(NamedTuple):
    """How much of an observation can actually move. See ``measure_variability``."""

    cells: int  #: numbers in one observation, counting every key except the masks
    varying: int  #: how many of them differ across the states measured
    fraction: float  #: ``varying / cells``
    cosine_raw: float  #: greatest pairwise cosine over the whole observation
    cosine_varying: float  #: the same over the varying cells alone
    states: int

    def __str__(self) -> str:
        return (
            f"{self.varying}/{self.cells} cells move ({100 * self.fraction:.1f}%) over "
            f"{self.states} states; max pairwise cosine {self.cosine_raw:.4f} raw, "
            f"{self.cosine_varying:.4f} on the cells that move"
        )


def measure_variability(
    builder: ObsBuilder,
    states: Sequence[BattleState],
    action_masks: Sequence[np.ndarray],
    team: int = 0,
) -> Variability:
    """What fraction of this builder's observation responds to the battle at all.

    WHY A CONSUMER WANTS THIS. A representation that has collapsed -- every board
    encoding to nearly the same vector -- looks exactly like slow learning, and the
    usual detector is a cosine between encoded states with a threshold under it.
    That threshold is meaningless without this number. Measured on the shipped
    spatial builder over eight boards differing in a unit's position, a destroyed
    tower and the elixir: 51 of 11 749 cells move, 0.4%, and the greatest pairwise
    cosine is 0.9998 with nothing whatever wrong. An encoder reporting 0.99 on that
    input is INCREASING discrimination, not losing it.

    So measure the input the same way you measure the encoding, on the same states,
    and compare the two. A cosine threshold chosen without the input's own cosine is
    worse than no threshold, because it will fire on a healthy encoder or stay quiet
    on a dead one depending only on how much of the observation happens to be
    static.

    THE SAME STATES IS A CONSTRAINT, NOT A CONVENIENCE. With 0.4% of cells moving,
    the baseline is dominated by which states were sampled: boards that differ only
    in elixir barely move the number, a board with a tower down moves it much more.
    Two people measuring the SAME encoder against baselines taken on different state
    sets will disagree about that encoder, and both will be right about what they
    measured. Take the baseline on the states the encoding was measured on, or the
    two numbers are not a pair.

    WHAT THIS IS NOT FOR: comparing two DIFFERENT builders with each other. The
    number is built to compare one representation against ITSELF -- an encoding
    against the input it came from, on the same states, as a ratio. Across builders
    it is not measuring the same property twice. ``EntityListObsBuilder`` is mostly
    empty canonically-sorted rows where one unit moving can permute a whole row;
    ``SpatialObsBuilder`` is a dense grid of counts where the same unit touches two
    tiles. Different sparsity, different magnitudes, different response to a small
    change in the state, so a lower cosine on one may mean it discriminates less or
    may mean cosine reads a sorted sparse row-set differently from a dense grid, and
    nothing in the scalar separates those. Measured, for the record: on eight boards
    the entity-list builder scores 0.9997 on its moving cells against the spatial
    builder's 0.9841, and that difference is NOT evidence that one is worse.

    What would settle it is whether a policy trained on each can tell the boards
    apart, which is a training question; a cheaper proxy is whether a small probe
    can recover a known state variable from each, which measures usable information
    rather than geometric spread. Neither is this function.

    The masks are excluded: they are legality, they are handed to the policy
    separately, and their variability says nothing about the representation.
    """
    if len(states) != len(action_masks):
        raise ValueError("one action mask per state")
    if len(states) < 2:
        raise ValueError("variability needs at least two states")
    rows = []
    for state, mask in zip(states, action_masks, strict=True):
        obs = builder.build(state, team, mask)
        rows.append(
            np.concatenate(
                [np.asarray(v, dtype=np.float64).ravel() for k, v in sorted(obs.items())
                 if k not in MASK_OBS_KEYS]
            )
        )
    block = np.asarray(rows)
    varying = block.max(axis=0) != block.min(axis=0)

    def worst_cosine(m: np.ndarray) -> float:
        if m.shape[1] == 0:
            return 1.0
        unit = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        cos = unit @ unit.T
        return float(cos[~np.eye(len(m), dtype=bool)].max())

    return Variability(
        cells=int(block.shape[1]),
        varying=int(varying.sum()),
        fraction=float(varying.mean()),
        cosine_raw=worst_cosine(block),
        cosine_varying=worst_cosine(block[:, varying]),
        states=len(states),
    )


def _put_one(v: np.ndarray, card: int, empty_index: int) -> None:
    """One-hot ``card`` into the zeroed vector field ``v``; an empty slot sets ``empty_index``."""
    v[empty_index if card == EMPTY_CARD else card] = 1


def _write_hand(
    one_flat: np.ndarray,
    cost: np.ndarray,
    afford: np.ndarray,
    hand: Sequence[int],
    cards: Sequence[CardInfo],
    elixir_milli: int,
    num_cards: int,
    max_mana: int,
    hand_costs: Sequence[int] | None = None,
) -> None:
    """Card one-hots, costs and affordable flags for one hand, into zeroed views. A slot
    is priced at ``hand_costs`` where given (see ``fair_fields``), else its listed elixir."""
    one = one_flat.reshape(HAND_SIZE, num_cards + 1)
    for i, c in enumerate(hand):
        if c == EMPTY_CARD:
            one[i, num_cards] = 1
            continue
        one[i, c] = 1
        listed = cards[c].elixir
        price = listed if hand_costs is None else int(hand_costs[i])
        cost[i] = (price if price >= 0 else listed) / max_mana
        afford[i] = 1.0 if price >= 0 and elixir_milli >= price * 1000 else 0.0


# ---------------------------------------------------------------------------
# The base builder
# ---------------------------------------------------------------------------


#: The layout ``ObsBuilder.save_memory`` writes; a new number when it changes. 2 (2026-11-05): the
#: header names the elixir laws the counts ran on (``MEMORY_LAWS``), where 1 named the whole
#: calibration's digest, so a royalesim release that moves only other values (a unit's, a spell's)
#: refused every saved memory although no count would change. ``load_memory`` still reads 1.
MEMORY_FORMAT = 2
#: What ``bind`` gives each memory from the catalogue, the calibration or the constructor. It is
#: not memory, so it is not saved: the catalogue's names, the elixir laws and the command delay in
#: the saved header say the two builders agree on it.
MATCH_MEMORY_BOUND = (
    "num_cards", "law", "cost", "is_mirror", "champions", "income", "income_law",
    # Not bound, but not saved either: the units on the board at the saved tick, which
    # ``load_memory`` reads off the state it restores into, so a memory saved before it loads.
    "units",
)
#: The bound fields that come from the calibration (and, for ``income``, from what the engine says
#: each unit pays): the arithmetic the elixir counts run on, saved in the header and compared.
MEMORY_LAWS = ("law", "income", "income_law")
ENEMY_FORMS_BOUND = ("num_cards", "champions", "cycles")
AIM_CLOCK_BOUND = ("after_ticks",)
UNIT_TRACK_BOUND: tuple[str, ...] = ()


def _refuse_a_stun_counted_early(
    memories: Mapping[int, MatchMemory], saved: Mapping[Any, Any], tick: int
) -> None:
    """Refuse a memory royalegym 0.1.36 or earlier saved at ``tick`` while a stun with two ticks
    or more to run held one of its producers, where stuns hold the timer. That version held a
    stunned producer's timer from the first tick of the interval it first saw the stun in, a
    tick before the engine does, and let it go a tick before the engine does: its
    ``record[5]``, the last tick it holds, is the state's tick plus its ``stun_ticks`` less
    one. Mid-stun its timer stands off the engine's by the tick it held early, which it makes
    up when it lets go. This count, shown the same stun at the next state, would hold it to
    the engine's end and never make it up. With one tick left (``record[5]`` the save's tick)
    or none, the next state cannot show the stun, and this count carries on as that version
    would have."""
    law = next(iter(memories.values())).income_law
    if law is None or not law.stun_pauses:
        return
    held = sorted({
        int(record[0])
        for seat in saved.values()
        for record in seat.get("producers", ())
        if record[5] > tick
    })
    if held:
        raise ValueError(
            f"the memory was saved by royalegym 0.1.36 or earlier while a stun held producer "
            f"{held} for more ticks: that version held a stunned producer's timer a tick early "
            "and made it up at the stun's end, which this count would not do. Save it again "
            "with this royalegym, or use one saved while no stun had two ticks or more to run"
        )


def _attrs(obj: Any, bound: Sequence[str]) -> dict[str, Any]:
    """Every attribute of a memory object but the bound ones: all of it, so a field added later
    is saved without anyone remembering to list it."""
    return {k: v for k, v in vars(obj).items() if k not in bound}


def _pack(x: Any) -> Any:
    """A memory value as plain msgpack data, tagged so ``_unpack`` gives back the same types:
    arrays with their dtype and shape, numpy scalars, tuples, sets and non-string dict keys."""
    if isinstance(x, np.ndarray):
        return {"nd": [x.dtype.str, list(x.shape), x.tolist()]}
    if isinstance(x, np.generic):
        return {"np": [x.dtype.str, x.item()]}
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, tuple):
        return {"tu": [_pack(v) for v in x]}
    if isinstance(x, list):
        return [_pack(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return {"se": [_pack(v) for v in sorted(x)]}
    if isinstance(x, dict):
        return {"di": [[_pack(k), _pack(v)] for k, v in x.items()]}
    raise TypeError(f"a memory holds a {type(x).__name__}, which save_memory cannot write")


def _unpack(x: Any) -> Any:
    if isinstance(x, list):
        return [_unpack(v) for v in x]
    if not isinstance(x, dict):
        return x
    ((tag, v),) = x.items()
    if tag == "nd":
        dtype, shape, data = v
        return np.asarray(data, dtype=np.dtype(dtype)).reshape(shape)
    if tag == "np":
        return np.dtype(v[0]).type(v[1])
    if tag == "tu":
        return tuple(_unpack(i) for i in v)
    if tag == "se":
        return {_unpack(i) for i in v}
    if tag == "di":
        return {_unpack(k): _unpack(val) for k, val in v}
    raise ValueError(f"a saved memory holds an unknown tag {tag!r}")


def _check_saved(
    objs: Mapping[int, Any], saved: Mapping[Any, Any], bound: Sequence[str], where: str
) -> None:
    """Refuse a saved part whose attributes are not exactly this builder's: a memory saved by
    another version of this package, which would restore some fields and leave others."""
    if sorted(saved) != sorted(objs):
        raise ValueError(f"the saved {where} is for seats {sorted(saved)}, not {sorted(objs)}")
    for team, obj in objs.items():
        want, got = set(_attrs(obj, bound)), set(saved[team])
        if want != got:
            raise ValueError(
                f"the saved {where} has fields {sorted(got - want)} this builder does not keep "
                f"and lacks {sorted(want - got)}: it was saved by another version of royalegym"
            )


def _restore(objs: Mapping[int, Any], saved: Mapping[Any, Any]) -> None:
    for team, obj in objs.items():
        for key, value in saved[team].items():
            setattr(obj, key, value)


class ObsBuilder(ABC):
    """state -> observation dict. Always includes ``action_mask``."""

    calibration: Calibration
    reveal: Reveal
    #: Whether the vector carries ``enemy_last_card``. Only SpatialObsBuilder's
    #: ``card_identity`` turns it on; every other builder keeps the shipped vector.
    enemy_last_card: bool = False
    #: Whether the vector carries the own evolution fields (and their progress), and the
    #: spatial planes the evolved units. Only SpatialObsBuilder's ``evolutions`` sets them.
    evolutions: bool = False
    evolution_progress: bool = False
    #: Whether the vector carries ``CARD_STATUS_FIELDS``. Only SpatialObsBuilder's
    #: ``card_status`` turns it on.
    card_status: bool = False
    #: Whether the vector carries ``BUTTON_INDEX_FIELDS`` (each own button k's card and status).
    #: Only SpatialObsBuilder's ``button_index`` turns it on; K is the parser's button count.
    button_index: bool = False
    #: Whether the vector carries ``enemy_queue_5_8`` (the enemy's cycle positions 5..8, as
    #: deduced from its plays). Only SpatialObsBuilder's ``enemy_queue`` turns it on.
    enemy_queue: bool = False
    #: Whether the counted bars take in the elixir the board pays: the Elixir Collector's
    #: payouts and the elixir a death pays (``MatchMemory.count_income``). No field moves; the
    #: counted ``enemy_elixir`` stays exact against a Collector. Only SpatialObsBuilder's
    #: ``elixir_income`` turns it on.
    elixir_income: bool = False
    #: Three vector options (2026-11-11), each off by default: which own buttons have a press
    #: waiting, the own plays waiting to run, and each enemy card's place in its cycle.
    own_button_pending: bool = False
    own_waiting_plays: bool = False
    enemy_card_cycle: bool = False
    #: One ``UnitTrack`` per seat when a builder shows each unit's motion (``unit_velocity``,
    #: ``unit_motion``), else None. Reset, saved and restored with the rest of the memory here.
    _tracks: dict[int, UnitTrack] | None = None

    @property
    def button_slots(self) -> int:
        """K for the ``button_index`` fields: the parser's buttons when on, else 0."""
        return int(getattr(self, "ability_buttons", 0)) if self.button_index else 0

    @property
    def button_pending_slots(self) -> int:
        """K for ``own_button_pending``: the parser's buttons when on, else 0."""
        return int(getattr(self, "ability_buttons", 0)) if self.own_button_pending else 0

    def _vector_flags(self) -> dict[str, Any]:
        """The vector options this builder runs, by ``vector_layout``'s keyword names."""
        return {
            "enemy_last_card": self.enemy_last_card,
            "evolutions": self.evolutions,
            "evolution_progress": self.evolution_progress,
            "card_status": self.card_status,
            "button_slots": self.button_slots,
            "enemy_queue": self.enemy_queue,
            "button_pending": self.button_pending_slots,
            "waiting_plays": self.own_waiting_plays,
            "enemy_card_cycle": self.enemy_card_cycle,
        }

    def _vector_config(self) -> dict[str, Any]:
        """The fixed-row flags for ``config()``, each only when on."""
        return {
            k: True
            for k in ("own_button_pending", "own_waiting_plays", "enemy_card_cycle")
            if getattr(self, k)
        }

    def __init__(
        self, reveal: Reveal | None = None, calibration: Calibration | None = None
    ) -> None:
        if isinstance(reveal, Mapping):
            # A JSON config gives the reveal as a dict ("reveal": {"enemy_elixir": true}). A
            # misspelt name would otherwise build the fair observation while the config says
            # it reveals, so unknown names and non-booleans are refused by name.
            known = set(Reveal.__dataclass_fields__)
            unknown = sorted(set(reveal) - known)
            if unknown:
                raise ValueError(
                    f"reveal names {unknown}, which Reveal does not have; its fields are "
                    f"{sorted(known)}"
                )
            odd = sorted(k for k, v in reveal.items() if not isinstance(v, bool))
            if odd:
                raise ValueError(f"reveal's {odd} must be true or false: {dict(reveal)}")
            reveal = Reveal(**reveal)
        if reveal is not None and not isinstance(reveal, Reveal):
            # The old constructors took ``reveal_enemy_elixir: bool`` in this
            # position. A bare True would otherwise be carried all the way to the
            # first ``reveal.enemy_elixir`` lookup and fail there, in a builder
            # that has already declared its observation space.
            raise TypeError(f"reveal must be a Reveal, not {reveal!r} (see obs.Reveal)")
        self.reveal = reveal or Reveal()
        if calibration is not None:
            self.calibration = calibration

    def bind(self, engine: Engine, action_parser: ActionParser) -> None:
        # ``mask_only``'s keys, shapes and dtypes, worked out on first use: bind changes them.
        self._blank: list[tuple[str, tuple[int, ...], Any]] | None = None
        if not hasattr(self, "calibration"):
            self.calibration = default_calibration()
        self.arena = engine.arena()
        self.cards = list(engine.cards())
        self.num_cards = len(self.cards)
        self.champion_ids = frozenset(c.card_id for c in self.cards if c.champion)
        # Whether the engine says when a flier is held on the ground (STATUS_GROUNDED). Without
        # it a flier counts as in the air, as every engine before royalesim 0.1.20 implied.
        bits = getattr(engine, "status_bits", lambda: None)()
        self.grounded_said = bool(bits) and "grounded" in bits
        if self.grounded_said:
            at = STATUS_BIT_NAMES.index("grounded")
            if bits[: at + 1] != list(STATUS_BIT_NAMES[: at + 1]):
                raise ValueError(
                    f"this engine names its status bits {bits}, and this package reads them "
                    f"as {list(STATUS_BIT_NAMES)}: a bit would be read under another name"
                )
        rules = engine.rules()
        # The parser's oracle when it was built from the same arena, rules and cards. Its
        # grids are memoised on everything they read (``PlacementOracle.grid_key``), so one
        # oracle serves both: Blue's ``enemy_troop_zone`` is the very grid Red's troop
        # mask needs, and with two oracles it was worked out twice per step.
        shared = getattr(action_parser, "oracle", None)
        if (
            isinstance(shared, PlacementOracle)
            and shared.arena == self.arena
            and shared.rules == rules
            and shared.cards == self.cards
        ):
            self.oracle = shared
        else:
            self.oracle = PlacementOracle(self.arena, rules, self.cards)
        self.mask_space = spaces.Box(0, 1, shape=(int(action_parser.space.n),), dtype=np.int8)
        self.mask_plane_shape = action_parser.mask_plane_shape()
        # A parser with ability buttons puts them last in the mask; they also go out on
        # their own as ``ability_ready``, the minimal observation of a hero's or a
        # champion's ability.
        with_buttons = getattr(action_parser, "ability_buttons", False)
        self.ability_buttons = (
            int(getattr(action_parser, "n_buttons", ABILITY_BUTTONS)) if with_buttons else 0
        )
        # A troop by KIND: a spell may carry a troop's placement (Heal) without its laws.
        self._troop_probe = next(
            (c for c in self.cards if c.placement == Placement.TROOP and not card_is_spell(c)),
            None,
        )
        self.max_mana = self.calibration.int("match.MAX_MANA")
        self.law = ElixirLaw.load(self.calibration)
        self.memory = {t: MatchMemory(self.num_cards, self.law) for t in TEAMS}
        for m in self.memory.values():
            m.bind(self.cards)
        if self.elixir_income:
            self._count_income(engine)
        if self.button_index and not self.ability_buttons:
            raise ValueError(
                "button_index names each ability button's card by index, and this action parser "
                "has no ability buttons; build it with TileActionParser(ability_buttons=True)"
            )
        if self.own_button_pending and not self.ability_buttons:
            raise ValueError(
                "own_button_pending says which ability buttons have a press waiting, and this "
                "action parser has no ability buttons; build it with "
                "TileActionParser(ability_buttons=True)"
            )
        if self.card_status:
            unstated = [c.name for c in self.cards if c.evo_cycle is None]
            if unstated:
                raise ValueError(
                    "card_status=True counts the enemy's evolution charge with each card's "
                    "evo_cycle (the catalogue's evo_cycle column, royalesim 0.1.8 on), and this "
                    f"engine states none for {len(unstated)} cards, e.g. {unstated[:3]}. Use an "
                    "engine that states it, or leave card_status off."
                )
        self.vec_size = sum(f.size for f in self.vector_layout())

    def _count_income(self, engine: Engine) -> None:
        """``elixir_income``: what each unit type pays, as the engine says (``unit_mana``), into
        both seats' memories. Refused on an engine that does not say, and on a calibration
        whose economy arms the count does not follow (``IncomeLaw.load``), since either would
        count a bar that is not the engine's."""
        mana = getattr(engine, "unit_mana", lambda: None)()
        if mana is None:
            raise ValueError(
                "elixir_income counts the elixir the board pays, and this engine does not say "
                "what each unit pays: it needs royalesim 0.1.43 or newer (Battle.unit_mana_json)"
            )
        by_type: dict[int, tuple[int, int, int, int]] = {}
        if mana:
            names = getattr(engine, "unit_types", lambda: None)()
            if not names:
                raise ValueError("elixir_income needs the engine's unit types (unit_types)")
            index = {name: i for i, name in enumerate(names)}
            missing = sorted(set(mana) - set(index))
            if missing:
                raise ValueError(f"the engine's unit_mana names {missing}, which unit_types lack")
            by_type = {index[name]: row for name, row in mana.items()}
        overrides = getattr(engine, "calibration_overrides", None) or {}
        law = IncomeLaw.load(self.calibration, self.law, overrides)
        if law.spawn_speed is not None and any(row[0] for row in by_type.values()):
            # economy.PRODUCTION_SPAWN_SPEED = buffed: the timer runs at its buffs'
            # SpawnSpeedMultiplier, which the card table the engine runs gives by buff name.
            speeds = getattr(engine, "buff_spawn_speeds", lambda: None)()
            if speeds is None:
                raise ValueError(
                    "elixir_income counts economy.PRODUCTION_SPAWN_SPEED = buffed, a producer's "
                    "timer run at its buffs' SpawnSpeedMultiplier, and this engine does not say "
                    "each buff's (RustEngine.buff_spawn_speeds: its buff kinds and the card table "
                    "it runs)"
                )
            # The times the table hangs each buff for date one that lands between two
            # observations; an engine that cannot say them leaves each at the interval's start.
            times = getattr(engine, "buff_times", lambda: None)()
            law = IncomeLaw.load(self.calibration, self.law, overrides, speeds, times)
        for m in self.memory.values():
            m.count_income(by_type, law)

    def reset(self, state: BattleState) -> None:
        """Called at the start of every episode: both seats forget the last one."""
        self.presses = None
        self.runs = None
        self.refunds = None
        cycles = tuple(int(c.evo_cycle or 0) for c in self.cards)
        self.enemy_forms = {
            t: EnemyForms(self.num_cards, self.champion_ids, cycles) for t in TEAMS
        }
        delay = getattr(self, "command_delay", (0, 0))
        for team, memory in self.memory.items():
            memory.seed(state, team)
            self.enemy_forms[team].seed(state, team, memory)
            memory.delay = [delay[team], delay[1 - team]]
        if self._tracks is not None:
            for track in self._tracks.values():
                track.reset()

    def see_presses(self, presses: Sequence[tuple[int, int]] | None) -> None:
        """The ability presses accepted since the last build, each ``(team, button)``, for
        the memories to charge (``MatchMemory.observe``); None reads them off the rows."""
        self.presses = None if presses is None else list(presses)

    def see_runs(self, runs: Sequence[tuple[int, int, str, int, int]] | None) -> None:
        """The delayed commands that ran or were dropped in the last step, as the engine
        reports them (``RustEngine.step_commands_run``), for the memories to charge exactly
        the presses that ran; None where the engine does not report them."""
        self.runs = None if runs is None else list(runs)

    def see_refunds(self, refunds: Sequence[tuple[int, int, int, int]] | None) -> None:
        """The presses the engine gave back in the last step (``RustEngine.step_refunds``):
        their units died before the effects took place. The memories credit each on its tick;
        None where the engine does not report them."""
        self.refunds = None if refunds is None else list(refunds)

    def counts_are_exact(self, team: int) -> bool:
        """Whether this seat's counted features are still provably right.

        False once the opponent's elixir count has been caught disagreeing with the
        bar it models (``MatchMemory``). A training run should log it: a policy
        trained on a match where it went False was reading an estimate in a slot
        documented as exact, and the whole argument for putting that slot in the
        fair set is that it is not an estimate.
        """
        return self.memory[team].exact

    # -- saving the memory (a resume mid-battle) -------------------------------

    def memory_state(self) -> dict[str, Any]:
        """Everything this builder carries from one build to the next, by part.

        ``save_memory`` writes it and ``load_memory`` puts it back. A builder that keeps more
        across steps adds its part here and restores it in ``load_memory_state`` (calling
        super in both), or a resume shows its policy that part as of a fresh start.
        """
        if not hasattr(self, "enemy_forms"):
            raise RuntimeError("the builder has no memory yet: reset it first")
        return {
            "memory": {t: _attrs(m, MATCH_MEMORY_BOUND) for t, m in self.memory.items()},
            "enemy_forms": {t: _attrs(f, ENEMY_FORMS_BOUND) for t, f in self.enemy_forms.items()},
            # The forms are counted only with card_status on; a builder that shows them cannot
            # restore a count nobody kept.
            "forms_counted": bool(self.card_status),
            "unit_track": (
                None
                if self._tracks is None
                else {t: _attrs(k, UNIT_TRACK_BOUND) for t, k in self._tracks.items()}
            ),
        }

    def load_memory_state(self, parts: Mapping[str, Any]) -> None:
        """Put back what ``memory_state`` returned, all of it or (on a refusal) none of it."""
        if self.card_status and not parts.get("forms_counted"):
            raise ValueError(
                "this builder shows the enemy's evolutions and heroes (card_status=True), and "
                "the saved memory never counted them: it was saved by a builder without "
                "card_status. Save the snapshot with the builder you train on."
            )
        tracks, held = self._tracks, parts.get("unit_track")
        if tracks is not None:
            if held is None:
                raise ValueError(
                    "this builder shows each unit's motion (unit_velocity or unit_motion), and "
                    "the saved memory never tracked it: it was saved by a builder without it. "
                    "Save the snapshot with the builder you train on."
                )
            _check_saved(tracks, held, UNIT_TRACK_BOUND, "unit track")
        _check_saved(self.memory, parts["memory"], MATCH_MEMORY_BOUND, "match memory")
        _check_saved(self.enemy_forms, parts["enemy_forms"], ENEMY_FORMS_BOUND, "enemy forms")
        _restore(self.memory, parts["memory"])
        _restore(self.enemy_forms, parts["enemy_forms"])
        if tracks is not None:
            _restore(tracks, held)

    def save_memory(self) -> bytes:
        """What each seat's observation remembers of the match, as bytes for ``load_memory``.

        Taken when both seats have been shown the current state (as the env does after every
        reset and step). Plain msgpack: loading it runs no code.
        """
        parts = self.memory_state()
        ticks = {m.tick for m in self.memory.values()}
        if len(ticks) != 1:
            raise RuntimeError(
                f"the seats' memories stand at ticks {sorted(ticks)}: build both seats' "
                "observations of one state before saving"
            )
        return msgspec.msgpack.encode({
            "format": MEMORY_FORMAT,
            "cards": [c.name for c in self.cards],
            "laws": self._memory_laws(),
            "command_delay": [int(d) for d in getattr(self, "command_delay", (0, 0))],
            "tick": ticks.pop(),
            "parts": _pack(parts),
        })

    def _memory_laws(self) -> dict[str, Any]:
        """``MEMORY_LAWS`` as both seats' memories hold them, in the form msgpack gives back."""
        laws = [
            msgspec.msgpack.decode(msgspec.msgpack.encode(
                {k: msgspec.to_builtins(getattr(m, k)) for k in MEMORY_LAWS}
            ))
            for m in self.memory.values()
        ]
        if any(law != laws[0] for law in laws):
            raise RuntimeError("the seats' memories run on different elixir laws")
        return laws[0]

    def load_memory(self, blob: bytes, state: BattleState) -> None:
        """Restore ``save_memory``'s bytes, after ``reset(state)``, where ``state`` is the battle
        the memory was saved in, at the tick it was saved at (an engine that loaded the same
        moment). The next build of ``state`` is then the observation each seat had there.

        Refuses, by name, a memory saved on another catalogue (card ids are positions in it),
        under other elixir laws or another command delay (the counts would run on other
        arithmetic), or at another tick. Any other calibration value may differ: the counts do
        not read it. A memory of format 1 (royalegym 0.1.27 and earlier) carries the whole
        calibration's digest rather than its laws, so it loads only under that calibration.

        A memory royalegym 0.1.36 or earlier saved with the income counted loads where this
        count runs as that version's did (``IncomeLaw.is_old_header``), unless a stun held a
        producer when it was saved and stuns hold the timer: that version held a stunned
        producer's timer from a tick early and let it go a tick early, so mid-stun its timer
        stands off this count's by a tick it did not save, and it is refused, by name.
        """
        try:
            saved = msgspec.msgpack.decode(blob)
        except msgspec.DecodeError as exc:
            raise ValueError(f"not a saved observation memory: {exc}") from exc
        fmt = saved.get("format") if isinstance(saved, dict) else None
        if fmt not in (1, MEMORY_FORMAT):
            raise ValueError(
                f"not a saved observation memory of format 1 or {MEMORY_FORMAT}: "
                f"{fmt if isinstance(saved, dict) else type(saved).__name__}"
            )
        names = [c.name for c in self.cards]
        if saved["cards"] != names:
            raise ValueError(
                f"the memory was saved on a catalogue of {len(saved['cards'])} cards that is not "
                f"this engine's ({len(names)}); card ids are positions in it, so every card it "
                "counted would be another card here"
            )
        # Whether the income was counted the way royalegym 0.1.36 and earlier counted it.
        old_income = fmt == 1
        if fmt == 1:
            if saved["calibration"] != calibration_digest(self.calibration):
                raise ValueError(
                    "the memory was saved under another calibration, whose elixir laws its "
                    "counts followed, by royalegym 0.1.27 or earlier, which kept the "
                    "calibration's digest rather than its laws: save it again with this engine"
                )
        else:
            income_law = next(iter(self.memory.values())).income_law
            want, got = self._memory_laws(), saved["laws"]
            differ = []
            for name in MEMORY_LAWS:
                a, b = want.get(name), got.get(name)
                if name == "income_law" and income_law and income_law.is_old_header(b):
                    old_income = True
                    continue
                if isinstance(a, dict) and isinstance(b, dict):
                    differ += [f"{name}.{f}" for f in sorted(set(a) | set(b), key=str)
                               if a.get(f) != b.get(f)]
                elif a != b:
                    differ.append(name)
            if differ:
                raise ValueError(
                    "the memory's counts ran on other elixir laws than this builder's "
                    f"({', '.join(differ)} differ), so they would not be this engine's counts: "
                    "save it again with this engine"
                )
        delay = [int(d) for d in getattr(self, "command_delay", (0, 0))]
        if saved["command_delay"] != delay:
            raise ValueError(
                f"the memory was saved with command delay {saved['command_delay']} and this "
                f"env runs {delay}; its counts date each play by its delay"
            )
        if saved["tick"] != state.tick:
            raise ValueError(
                f"the memory was saved at tick {saved['tick']} and the battle is at tick "
                f"{state.tick}: load it into the state it was saved with"
            )
        parts = _unpack(saved["parts"])
        if old_income:
            _refuse_a_stun_counted_early(self.memory, parts["memory"], saved["tick"])
        self.load_memory_state(parts)
        for team, memory in self.memory.items():
            memory.see_units(state, team)

    def vector_layout(self) -> list[VectorField]:
        """The flat vector's fields, in order, for this builder's ``Reveal``."""
        return vector_layout(self.num_cards, self.reveal, **self._vector_flags())

    def vector_offsets(self) -> dict[str, slice]:
        """``key -> slice`` into the flat vector this builder writes."""
        return vector_offsets(self.num_cards, self.reveal, **self._vector_flags())

    def channel_names(self) -> list[str]:
        """The names of the feature planes / columns this builder writes, in order.

        None by default: a builder with no planes or columns need not write this.
        """
        return []

    def spatial_layout(self) -> tuple[tuple[str, bool], ...]:
        """``(channel name, is static)`` per spatial plane, or empty if there are none.

        STATIC means a function of the arena alone: the same numbers every tick, in
        every battle, for a given seat. A consumer that stores observations can hold
        those planes once instead of once per transition, and this says which they
        are rather than leaving it to be inferred by sampling states and hoping none
        of the others happened to be constant.
        """
        return ()

    def config(self) -> dict[str, Any]:
        """Constructor state, JSON-able, for ``ClashParallelEnv.config()``."""
        return {"reveal": self.reveal.as_dict()}

    def _mask_space_entries(self) -> dict[str, spaces.Space[Any]]:
        out: dict[str, spaces.Space[Any]] = {"action_mask": self.mask_space}
        if self.mask_plane_shape is not None:
            out["mask_planes"] = spaces.Box(0, 1, shape=self.mask_plane_shape, dtype=np.int8)
        if self.ability_buttons:
            out["ability_ready"] = spaces.Box(0, 1, shape=(self.ability_buttons,), dtype=np.int8)
        return out

    def _mask_entries(self, action_mask: np.ndarray) -> dict[str, np.ndarray]:
        """``action_mask`` flat, and ``mask_planes`` as a VIEW of the same buffer.

        A view because the action space is laid out as ``1 + slot * ny * nx + y * nx
        + x`` (action.py), so the planes need no arithmetic at all -- which is the
        whole reason they are cheaper than the zone channels they replace. The two
        keys therefore alias each other and the env's own mask, as ``action_mask``
        already did: read them, do not write to them. Every vector env copies on
        the way into its batch.
        """
        flat = action_mask.astype(np.int8, copy=False)
        out = {"action_mask": flat}
        if self.mask_plane_shape is not None:
            n = int(np.prod(self.mask_plane_shape))
            out["mask_planes"] = flat[1 : 1 + n].reshape(self.mask_plane_shape)
        if self.ability_buttons:
            out["ability_ready"] = flat[len(flat) - self.ability_buttons :]
        return out

    def mask_only(self, action_mask: np.ndarray) -> dict[str, np.ndarray]:
        """An observation that holds only legality: every key ``build`` returns, at its shape and
        dtype, all zero but the mask entries (``action_mask``, ``mask_planes``,
        ``ability_ready``, as ``build`` writes them).

        For a seat whose player reads nothing else -- the scripted opponents read
        ``mask_planes`` -- at a small fraction of a build's cost. It sees no state, so the
        seat's memory does not move: an episode either builds a seat's observations from its
        first step or never does (``ClashParallelEnv.reset``'s ``mask_only``).
        """
        blank = getattr(self, "_blank", None)
        if blank is None:
            blank = [(k, s.shape, s.dtype) for k, s in self.observation_space().spaces.items()]
            self._blank = blank
        out = {k: np.zeros(shape, dtype=dtype) for k, shape, dtype in blank}
        out.update(self._mask_entries(action_mask))
        return out

    def _vector(self, state: BattleState, team: int) -> np.ndarray:
        memory = self.memory[team]
        # Whenever the env said which presses it accepted, even none: the memory then charges
        # exactly those and never reads presses off the rows. "None accepted" is NOT "the rows
        # show none": under a command delay a press accepted on one step runs, and flips its
        # row, on a later step whose list is empty, and the rows would charge it a second time
        # (about half of the battles with hero presses went inexact). Without a list (a builder
        # used outside the env), the rows are all there is.
        presses = getattr(self, "presses", None)
        runs = getattr(self, "runs", None)
        refunds = getattr(self, "refunds", None)
        given: dict[str, Any] = {}
        if presses is not None:
            given["presses"] = presses
        if runs is not None:
            given["runs"] = runs
        if refunds is not None:
            given["refunds"] = refunds
        memory.observe(state, team, **given)
        # The flag goes only when it is ON, and by keyword. With it off this is the exact call
        # it was before D2, so anything that wraps or substitutes build_vector with the old
        # six arguments keeps working -- this suite's own plant tests do, and the first
        # version of this line broke two of them by always passing a seventh.
        extra: dict[str, Any] = {"enemy_last_card": True} if self.enemy_last_card else {}
        if self.evolutions:
            extra["evolutions"] = True
        if self.evolution_progress:
            extra["evolution_progress"] = True
        if self.card_status:
            forms = self.enemy_forms[team]
            forms.see(state, team, memory)
            extra["card_status"] = True
            extra["enemy_forms"] = forms
        if self.button_slots:
            extra["button_slots"] = self.button_slots
        if self.enemy_queue:
            extra["enemy_queue"] = True
        if self.own_button_pending:
            extra["button_pending"] = self.button_pending_slots
        if self.own_waiting_plays:
            extra["waiting_plays"] = True
            extra["arena"] = self.arena
        if self.enemy_card_cycle:
            extra["enemy_card_cycle"] = True
        return build_vector(
            state, team, self.cards, self.max_mana, self.reveal, memory, **extra
        )

    @abstractmethod
    def observation_space(self) -> spaces.Dict: ...

    @abstractmethod
    def build(self, state: BattleState, team: int, action_mask: np.ndarray) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Spatial builder (the default)
# ---------------------------------------------------------------------------

FAIR_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_ground_troops", "count of own troops on the ground whose centre is in the tile"),
    ("own_air_troops", "count of own troops in the air"),
    ("own_buildings", "count of own buildings (crown towers have their own channel)"),
    ("own_towers", "count of own crown towers by centre"),
    ("own_hp", "sum of own entity hp / 1000 in the tile"),
    ("enemy_ground_troops", "count of enemy troops on the ground"),
    ("enemy_air_troops", "count of enemy troops in the air"),
    ("enemy_buildings", "count of enemy buildings"),
    ("enemy_towers", "count of enemy crown towers"),
    ("enemy_hp", "sum of enemy entity hp / 1000"),
    ("own_deploying", "count of own entities still in their deploy timer"),
    ("enemy_deploying", "count of enemy entities still in their deploy timer"),
    ("water", "fraction of the tile's 4 half-cells that are water (static)"),
    ("no_deploy", "fraction of the tile's 4 half-cells flagged no-deploy (static)"),
    ("enemy_troop_zone", "1 where the enemy could place a TROOP now (in no mask)"),
    ("own_spells", "count of my live spell objects whose current centre is in the tile"),
    ("enemy_spells", "count of enemy live spell objects whose current centre is in the tile"),
    (
        "own_spell_aim",
        "count of my live spells whose aim point is in the tile (landing point; roll end)",
    ),
    ("own_stunned", "count of my entities with stun_ticks > 0"),
    ("enemy_stunned", "count of enemy entities with stun_ticks > 0"),
]

REVEAL_SPATIAL_CHANNELS: dict[str, tuple[str, str]] = {
    "enemy_spell_aim": (
        "enemy_spell_aim",
        "count of enemy live spells whose aim point is in the tile (Reveal.enemy_spell_aim)",
    ),
}


#: The two planes ``SpatialObsBuilder(evolutions=True)`` adds, after the fair ones and
#: before any revealed one. Fair: an evolved unit looks different on the board.
EVOLVED_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_evolved", "count of own evolved units (troops, buildings) whose centre is in the tile"),
    ("enemy_evolved", "count of enemy evolved units whose centre is in the tile"),
]


#: The plane ``SpatialObsBuilder(spell_aim_after_ticks=k)`` adds: fair because it shows an enemy
#: spell's target only once a player could read it off the screen (``SpellAimClock``).
SEEN_AIM_CHANNEL: tuple[str, str] = (
    "enemy_spell_aim_seen",
    "count of enemy spells whose landing point is in the tile, once a player could read it",
)


#: The planes ``SpatialObsBuilder(heroes=True)`` adds, after every other optional fair plane.
#: Fair: a hero looks different on the board, and its one ability shows when it fires, so a
#: player knows whether the enemy's hero has used its charge. A champion is not a hero form:
#: its units are not counted, whatever their status bits say (``hero_channels``).
HERO_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_hero", "count of own hero units whose centre is in the tile"),
    ("enemy_hero", "count of enemy hero units whose centre is in the tile"),
    (
        "enemy_hero_unspent",
        "count of enemy hero units in the tile whose one ability charge is not used yet",
    ),
]


#: The planes ``SpatialObsBuilder(unit_status=True)`` adds, after the hero planes. Fair: a
#: shield is drawn over its unit, a raged unit glows, a slowed one is tinted with cold, and a
#: unit's target is the engine's, which a player reads off where it walks and what it hits.
STATUS_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_shield", "own units' shield hp left, summed in the tile / HP_SCALE"),
    ("enemy_shield", "enemy units' shield hp left, summed in the tile / HP_SCALE"),
    (
        "own_raged",
        "count of own raged units (a Rage spell's, an evolved Barbarian's, a Barbarian King's)",
    ),
    ("enemy_raged", "count of enemy raged units"),
    (
        "own_slowed",
        "count of own units slowed by cold (Ice Wizards', Giant Snowballs', hero Ice Golems')",
    ),
    ("enemy_slowed", "count of enemy units slowed by cold"),
    ("own_on_tower", "count of own units whose current target is a crown tower"),
    ("enemy_on_tower", "count of enemy units whose current target is a crown tower"),
    ("own_on_building", "count of own units whose target is a building, not a crown tower"),
    ("enemy_on_building", "count of enemy units whose target is a building, not a crown tower"),
    ("own_hp_frac", "hp / max hp of the own unit with the most max hp in the tile, permille"),
    ("enemy_hp_frac", "hp / max hp of the enemy unit with the most max hp in the tile, permille"),
    ("own_invisible", "count of own invisible units (STATUS_INVISIBLE), where they stand"),
    ("enemy_invisible", "count of enemy invisible units, where they stand"),
    ("own_underground", "count of own units tunnelling (STATUS_UNDERGROUND)"),
    ("enemy_underground", "count of enemy units tunnelling"),
    ("own_hidden", "count of own buildings hidden in the ground (STATUS_HIDDEN)"),
    ("enemy_hidden", "count of enemy buildings hidden in the ground"),
]
#: The buff families the status planes read, by the names of their members: every buff row
#: drawn as a Rage (the unit moves and hits 30% faster), and every one drawn with the cold's tint
#: that slows the unit without stopping it (an Ice Wizard's 30%, an evolved Giant Snowball's
#: 35%). A unit's ``buffs`` entry joins rows the engine treats alike with "|", and a unit is
#: counted when any member of it is in a family: matched by a member's name, never by the whole
#: string, which grows when the engine adds a member. The engine's groups are not these
#: families: a row with the same look stays a group of its own when its numbers, stacking or
#: ignore lists differ (the hero Ice Wizard's IceWizardHeroSlow, the evolved Barbarians'
#: Barbarian_EVO_Rage, the evolved Giant Snowball's two), and royalesim 0.1.67 takes
#: BarbarianKing_Rage_Buff, a Barbarian King's quest, out of the Rage's group.
#: tests/test_unit_status_obs.py reads every card table the engine has and fails on a row with
#: a family's effect that is not named here. A Freeze is not here: it stops the unit and sets
#: ``stun_ticks``, which ``own_stunned`` / ``enemy_stunned`` count.
RAGE_BUFFS = frozenset({"Rage", "Barbarian_EVO_Rage", "BarbarianKing_Rage_Buff"})
SLOW_BUFFS = frozenset({
    "IceWizardSlowDown",
    "IceWizardCold",
    "IceGolemiteHero_Slow_Buff_Tower",
    "IceWizardHeroCold",
    "IceWizardHero_SlowBuff",
    "IceWizardHeroSlow",
    "snowball_spell_ev1_hit",
    "snowball_spell_ev1_after_release",
})

#: The planes ``SpatialObsBuilder(unit_actions=True)`` adds, after the status planes: what a
#: unit is doing, from royalesim 0.1.8's columns (``EntityState.charge``, ``dest_x`` /
#: ``dest_y``, ``ability_ticks``) and status bits. A tunneller's landing tile shows from its
#: first tick under (owner 2026-10-03: everything as soon as the engine has it).
ACTION_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_charge", "the most build-up of an own unit in the tile, permille / 1000"),
    ("enemy_charge", "the most build-up of an enemy unit in the tile, permille / 1000"),
    ("own_charged", "count of own units fully charged (STATUS_CHARGED)"),
    ("enemy_charged", "count of enemy units fully charged"),
    ("own_windup", "count of own units winding up an ability (STATUS_WINDUP)"),
    ("enemy_windup", "count of enemy units winding up an ability"),
    ("own_ability_active", "count of own units with an ability running (STATUS_ABILITY_ACTIVE)"),
    ("enemy_ability_active", "count of enemy units with an ability running"),
    ("own_ability_ticks", "the most ability ticks left of an own unit in the tile / scale"),
    ("enemy_ability_ticks", "the most ability ticks left of an enemy unit in the tile / scale"),
    ("own_clone", "count of own units that are a Clone's copies (STATUS_CLONE)"),
    ("enemy_clone", "count of enemy units that are a Clone's copies"),
    ("own_tunnel_dest", "count of own tunnellers that will come up in the tile"),
    ("enemy_tunnel_dest", "count of enemy tunnellers that will come up in the tile"),
]

#: The planes ``SpatialObsBuilder(unit_velocity=True)`` adds, after the action planes: how far
#: each unit moved since this seat's last observation, in its own frame, as tiles per
#: ``VELOCITY_TICKS`` ticks (2026-11-11), each axis clipped to
#: ``VELOCITY_CLIP_MILLI``. Split by sign, since a plane holds no negative value; summed over the
#: units in the tile. +y is toward the enemy king for both seats. Crown towers are in none of them,
#: and a unit the seat did not see at its last observation adds nothing.
VELOCITY_SPATIAL_CHANNELS: list[tuple[str, str]] = [
    ("own_dx_plus", "own units' motion toward +x, tiles per 5 ticks, summed"),
    ("enemy_dx_plus", "enemy units' motion toward +x, tiles per 5 ticks, summed"),
    ("own_dx_minus", "own units' motion toward -x, tiles per 5 ticks, summed"),
    ("enemy_dx_minus", "enemy units' motion toward -x, tiles per 5 ticks, summed"),
    ("own_dy_plus", "own units' motion toward the enemy king (+y), tiles per 5 ticks, summed"),
    ("enemy_dy_plus", "enemy units' motion away from the own king (+y), tiles per 5 ticks"),
    ("own_dy_minus", "own units' motion toward the own king (-y), tiles per 5 ticks, summed"),
    ("enemy_dy_minus", "enemy units' motion toward the own king (-y), tiles per 5 ticks, summed"),
]
#: The window ``VELOCITY_SPATIAL_CHANNELS`` measure motion over: 5 ticks, 250 ms. The
#: real gap since the seat's last observation is scaled to it, so 250 and 500 ms decisions read
#: the same speed.
VELOCITY_TICKS = 5
#: Each axis's motion is clipped to 3 tiles per window, in thousandths of a tile.
VELOCITY_CLIP_MILLI = 3000


def spatial_channels(
    reveal: Reveal | None = None,
    evolutions: bool = False,
    spell_aim: bool = False,
    heroes: bool = False,
    unit_status: bool = False,
    unit_actions: bool = False,
    unit_velocity: bool = False,
) -> list[tuple[str, str]]:
    """The spatial channels: the fair ones, then the evolved-unit pair, the readable enemy spell
    targets, the hero planes, the unit status planes, the unit action planes and the unit
    velocity planes when asked for, then the revealed ones. Each optional block is appended
    after the ones before it, so turning one on moves no existing plane."""
    rev = reveal or Reveal()
    out = list(FAIR_SPATIAL_CHANNELS)
    if evolutions:
        out.extend(EVOLVED_SPATIAL_CHANNELS)
    if spell_aim:
        out.append(SEEN_AIM_CHANNEL)
    if heroes:
        out.extend(HERO_SPATIAL_CHANNELS)
    if unit_status:
        out.extend(STATUS_SPATIAL_CHANNELS)
    if unit_actions:
        out.extend(ACTION_SPATIAL_CHANNELS)
    if unit_velocity:
        out.extend(VELOCITY_SPATIAL_CHANNELS)
    for field, entry in REVEAL_SPATIAL_CHANNELS.items():
        if getattr(rev, field):
            out.append(entry)
    return out


# The fair channel list, for callers that want the default set without a Reveal.
SPATIAL_CHANNELS: list[tuple[str, str]] = spatial_channels()

# Channels that are a function of the arena alone -- see ObsBuilder.spatial_layout.
STATIC_CHANNELS = frozenset({"water", "no_deploy"})

ENTITY_CHANNELS = 12  # the first 12 channels are rasterised from state.entities
TEAM_STRIDE = 5  # own_ground .. own_hp, then the same five for the enemy
HP_CHANNELS = (4, 9)  # own_hp, enemy_hp
# ``spell_channels`` rows, in its own fixed order (independent of the Reveal).
SPELL_ROWS = (
    "own_spells",
    "enemy_spells",
    "own_spell_aim",
    "enemy_spell_aim",
    "own_stunned",
    "enemy_stunned",
)


def _clamped_cell(arena: Arena, team: int, x: int, y: int) -> int:
    """Flat own-frame centre tile (``ty * tiles_x + tx``), clamped onto the board, as ``_tile``."""
    ox, oy = to_own(arena, team, x, y)
    tx = ox // arena.subtile
    ty = oy // arena.subtile
    tx = 0 if tx < 0 else (arena.tiles_x - 1 if tx >= arena.tiles_x else tx)
    ty = 0 if ty < 0 else (arena.tiles_y - 1 if ty >= arena.tiles_y else ty)
    return ty * arena.tiles_x + tx


#: The last entities ``_entity_cells`` read (as a tuple: a list changed in place is a new key),
#: the seat, arena and frame function, and the cells: the five plane functions of one build read
#: the same entities for the same seat. EntityState is frozen, so equal entities sit on equal
#: tiles; ``to_own`` is part of the key, so a planted frame function never reads cells another
#: one worked out.
_CELLS_CACHE: list[Any] = [None]


def _entity_cells(entities: Sequence[EntityState], team: int, arena: Arena) -> list[int]:
    """Each entity's flat own-frame centre tile (``_clamped_cell``), in list order."""
    key = (tuple(entities), team, arena, to_own)
    held = _CELLS_CACHE[0]
    if held is not None and held[0] == key:
        cells: list[int] = held[1]
        return cells
    cells = [_clamped_cell(arena, team, e.x, e.y) for e in entities]
    _CELLS_CACHE[0] = (key, cells)
    return cells


def _planes_from(arena: Arena, planes: int, index: list[int]) -> np.ndarray:
    """float32 [planes, tiles_y, tiles_x] of how often each flat index occurs: whole counts kept
    as Python ints and written once, so exact in float32, as the int64 accumulator's were.
    A dozen entities touch a few dozen cells, so counting them here beats any array pass."""
    out = np.zeros((planes, arena.tiles_y, arena.tiles_x), dtype=np.float32)
    counts: dict[int, int] = {}
    for i in index:
        counts[i] = counts.get(i, 0) + 1
    flat = out.reshape(-1)
    for i, n in counts.items():
        flat[i] = n
    return out


def _write_scaled_sums(flat: np.ndarray, index: list[int], weights: list[int]) -> None:
    """Write each flat index's integer weight sum / ``HP_SCALE`` into the zeroed ``flat``. The
    sum is a Python int, exact; one float64 division (the int is far below 2**53, so it is the
    int64 accumulator's value) and one rounding to float32, as before."""
    sums: dict[int, int] = {}
    for i, w in zip(index, weights, strict=True):
        sums[i] = sums.get(i, 0) + w
    for i, s in sums.items():
        flat[i] = s / HP_SCALE


def entity_channels(
    entities: Sequence[EntityState], team: int, arena: Arena, grounded_said: bool = False
) -> np.ndarray:
    """The first ``ENTITY_CHANNELS`` channels, float32 [12, tiles_y, tiles_x], seen by ``team``.

    A troop goes in the air channel while it is in the air (``protocol.in_the_air``): a flier
    a Vines catch holds on the ground counts as a ground troop for the hold, where an engine
    says it (``grounded_said``, ``STATUS_GROUNDED``).

    Every cell is an INTEGER sum (counts, raw hp) converted to float32 exactly once,
    so the result is a function of the entity SET and cannot depend on list order
    (module doc). hp: int64 / HP_SCALE in float64 (exact for any sum below 2**53),
    then one rounding to float32. Crown towers are counted in their OWN channel and
    not in ``own_buildings`` / ``enemy_buildings``: a Cannon and a princess tower
    pose different problems, and one channel holding both could not say which it
    was. Module-level so a test can plant the old order-dependent float
    accumulation back in.
    """
    plane = arena.tiles_y * arena.tiles_x
    counted: list[int] = []
    at: list[int] = []
    hp: list[int] = []
    for e, cell in zip(entities, _entity_cells(entities, team, arena), strict=True):
        own = e.team == team
        base = 0 if own else TEAM_STRIDE
        if e.kind == EntityKind.TROOP:
            channel = base + (1 if in_the_air(e, grounded_said) else 0)
        elif e.kind == EntityKind.BUILDING:
            channel = base + 2
        else:
            channel = base + 3
        counted.append(channel * plane + cell)
        at.append((base + 4) * plane + cell)
        hp.append(e.hp)
        if e.deploy_ticks > 0:
            counted.append((10 if own else 11) * plane + cell)
    out = _planes_from(arena, ENTITY_CHANNELS, counted)
    _write_scaled_sums(out.reshape(-1), at, hp)
    return out


def _tile(arena: Arena, team: int, x: int, y: int) -> tuple[int, int]:
    """Own-frame tile of an engine-frame point, clamped onto the board (a Log's roll
    end point can lie past the arena edge)."""
    ox, oy = to_own(arena, team, x, y)
    return (
        min(max(oy // arena.subtile, 0), arena.tiles_y - 1),
        min(max(ox // arena.subtile, 0), arena.tiles_x - 1),
    )


def spell_channels(state: BattleState, team: int, arena: Arena) -> np.ndarray:
    """The ``SPELL_ROWS``, float32 [6, tiles_y, tiles_x], seen by ``team``.

    Always all six rows, whatever the Reveal: the builder decides which of them
    reach the observation, so this stays one function with one layout that a test
    can plant a defect into. Integer counts converted once, like
    ``entity_channels``, so the result is a function of the spell and entity SETS.
    """
    acc = np.zeros((len(SPELL_ROWS), arena.tiles_y, arena.tiles_x), dtype=np.int64)
    for sp in state.spells:
        side = 0 if sp.team == team else 1
        ty, tx = _tile(arena, team, sp.x, sp.y)
        acc[side, ty, tx] += 1
        ty, tx = _tile(arena, team, sp.aim_x, sp.aim_y)
        acc[2 + side, ty, tx] += 1
    for e in state.entities:
        if e.stun_ticks > 0:
            ty, tx = _tile(arena, team, e.x, e.y)
            acc[4 if e.team == team else 5, ty, tx] += 1
    out: np.ndarray = acc.astype(np.float32)
    return out


def evolved_channels(entities: Sequence[EntityState], team: int, arena: Arena) -> np.ndarray:
    """float32 [2, tiles_y, tiles_x], seen by ``team``: own, then enemy, evolved units.

    Counted on the centre tile, as ``entity_channels`` counts troops, from each unit's
    ``STATUS_EVOLVED`` bit. A hero's unit carries ``STATUS_HERO`` instead and is not
    counted. An engine that does not report the bits (``status_flags`` -1) is refused:
    reading "not reported" as "not evolved" would hand a network zeros that look like an
    answer. Module-level so a test can plant a defect in it.
    """
    acc = np.zeros((2, arena.tiles_y, arena.tiles_x), dtype=np.int64)
    for e in entities:
        status = status_of(e)  # towers too: an engine that reports the bits reports theirs
        if status is None:
            raise ValueError(
                f"evolutions=True, but this engine does not report which units are evolved "
                f"(entity uid {e.uid} has no status_flags). Use an engine that reports them, "
                "such as RustEngine, or leave evolutions off."
            )
        if status & STATUS_EVOLVED and e.kind not in TOWER_KINDS:
            ty, tx = _tile(arena, team, e.x, e.y)
            acc[0 if e.team == team else 1, ty, tx] += 1
    out: np.ndarray = acc.astype(np.float32)
    return out


def hero_channels(
    state: BattleState, team: int, arena: Arena, champions: frozenset[int] = frozenset()
) -> np.ndarray:
    """float32 [3, tiles_y, tiles_x], seen by ``team``: own heroes, enemy heroes, and the enemy
    heroes whose one ability charge is not used yet (``HERO_SPATIAL_CHANNELS``).

    Counted on the centre tile, from each unit's ``STATUS_HERO`` bit. An engine that does not
    report the bits is refused, as ``evolved_channels`` refuses it. An enemy hero's charge is
    read from the enemy's button row that names its card, and from that row's ``spent`` column
    alone: ``available`` and ``cost`` are not on a player's screen for the enemy's buttons. A
    hero no row names is refused rather than guessed. Module-level so a test can plant a defect.

    ``champions``: the card ids the catalogue calls champions (``CardInfo.champion``). Their
    units are skipped: royalesim up to 0.1.19 sets ``STATUS_HERO`` on a champion's unit too,
    and a champion is not a hero form (before royalesim 0.1.68 a Golden Knight's row never read
    spent, and a Boss Bandit's reads spent only from her second press, so either would sit in
    ``enemy_hero_unspent`` long after using its ability).
    """
    spent: dict[int, int] = {}
    for r in map(ability_row, state.players[1 - team].abilities):
        if r.card_id != EMPTY_CARD:
            spent[r.card_id] = r.spent
    acc = np.zeros((3, arena.tiles_y, arena.tiles_x), dtype=np.int64)
    for e in state.entities:
        status = status_of(e)
        if status is None:
            raise ValueError(
                f"heroes=True, but this engine does not report which units are heroes "
                f"(entity uid {e.uid} has no status_flags). Use an engine that reports them, "
                "such as RustEngine, or leave heroes off."
            )
        if not status & STATUS_HERO or e.kind in TOWER_KINDS or e.card_id in champions:
            continue
        ty, tx = _tile(arena, team, e.x, e.y)
        if e.team == team:
            acc[0, ty, tx] += 1
            continue
        acc[1, ty, tx] += 1
        if e.card_id not in spent:
            raise ValueError(
                f"enemy hero uid {e.uid} (card {e.card_id}) is on the board, but no ability "
                f"row names its card (the enemy's rows: {state.players[1 - team].abilities}), "
                "so whether its charge is used cannot be read"
            )
        if spent[e.card_id] == 0:
            acc[2, ty, tx] += 1
    out: np.ndarray = acc.astype(np.float32)
    return out


def status_channels(entities: Sequence[EntityState], team: int, arena: Arena) -> np.ndarray:
    """float32 [18, tiles_y, tiles_x], seen by ``team``: ``STATUS_SPATIAL_CHANNELS``.

    Counted on the centre tile like ``entity_channels``: shield hp summed as an integer and
    scaled once by ``HP_SCALE``, raged and slowed units counted (``RAGE_BUFFS``, ``SLOW_BUFFS``),
    units whose ``target_uid`` is a crown tower's uid (a locked unit ignores a building put
    down to pull it) or another building's, each side's strongest unit's hp fraction (the
    largest max hp, ties to the lowest uid, so a function of the entity set), and units with
    the invisible, underground or hidden bit. Crown towers are in none of them.
    An engine that does not report status bits is refused, as ``evolved_channels`` refuses it:
    such an engine predates the shield and buff fields too, and their defaults (no shield, no
    buffs) would read as an answer. Module-level so a test can plant a defect in it.
    """
    planes = len(STATUS_SPATIAL_CHANNELS)
    plane = arena.tiles_y * arena.tiles_x
    towers = {e.uid for e in entities if e.kind in TOWER_KINDS}
    buildings = {e.uid for e in entities if e.kind == EntityKind.BUILDING}
    strongest: dict[int, tuple[int, int, int, int]] = {}
    bits = ((STATUS_INVISIBLE, 12), (STATUS_UNDERGROUND, 14), (STATUS_HIDDEN, 16))
    counted: list[int] = []
    at: list[int] = []
    shield: list[int] = []
    for e, cell in zip(entities, _entity_cells(entities, team, arena), strict=True):
        status = status_of(e)
        if status is None:
            raise ValueError(
                f"unit_status=True, but this engine does not report unit status (entity uid "
                f"{e.uid} has no status_flags). Use an engine that reports it, such as "
                "RustEngine, or leave unit_status off."
            )
        if e.kind in TOWER_KINDS:
            continue
        side = 0 if e.team == team else 1
        at.append(side * plane + cell)
        shield.append(e.shield)
        if e.buffs:
            members = {m for name, _ in e.buffs for m in name.split("|")}
            if members & RAGE_BUFFS:
                counted.append((2 + side) * plane + cell)
            if members & SLOW_BUFFS:
                counted.append((4 + side) * plane + cell)
        if e.target_uid in towers:
            counted.append((6 + side) * plane + cell)
        elif e.target_uid in buildings:
            counted.append((8 + side) * plane + cell)
        if status:
            for bit, p in bits:
                if status & bit:
                    counted.append((p + side) * plane + cell)
        key = (10 + side) * plane + cell
        held = strongest.get(key)
        if held is None or (e.max_hp, -e.uid) > (held[0], -held[1]):
            strongest[key] = (e.max_hp, e.uid, e.hp, max(1, e.max_hp))
    out = _planes_from(arena, planes, counted)
    flat = out.reshape(-1)
    _write_scaled_sums(flat, at, shield)
    for key, (_, _, hp, max_hp) in strongest.items():
        # In permille, rounded in integers and written as float32(q) / 1000: a plane that
        # stores as uint16 x 1000 exactly (RoyaleImitate's shards refuse anything else), so a
        # live bot reads what the clone trained on.
        q = (2000 * min(max(hp, 0), max_hp) + max_hp) // (2 * max_hp)
        flat[key] = np.float32(q) / np.float32(1000)
    return out


def action_channels(state: BattleState, team: int, arena: Arena) -> np.ndarray:
    """float32 [14, tiles_y, tiles_x], seen by ``team``: ``ACTION_SPATIAL_CHANNELS``.

    Counted on the centre tile like ``entity_channels``; charge and ability ticks are the most
    on the tile, a tunneller is counted at its landing tile. Crown towers are in none of them.
    An engine before royalesim 0.1.8 sends -1, "not said", for every unit's charge, and is
    refused rather than read as a board where nothing charges. Module-level for plants.
    """
    planes = len(ACTION_SPATIAL_CHANNELS)
    plane = arena.tiles_y * arena.tiles_x
    charge: dict[int, int] = {}  # the most on a (side, cell): charge, then ability ticks
    ticks: dict[int, int] = {}
    bits = ((STATUS_CHARGED, 2), (STATUS_WINDUP, 4), (STATUS_ABILITY_ACTIVE, 6), (STATUS_CLONE, 10))
    counted: list[int] = []
    entities = state.entities
    for e, cell in zip(entities, _entity_cells(entities, team, arena), strict=True):
        status = status_of(e)
        if status is None or e.charge < 0:
            raise ValueError(
                "unit_actions=True, but this engine does not report what units are doing "
                f"(entity uid {e.uid}: status_flags {e.status_flags}, charge {e.charge}). It "
                "needs royalesim 0.1.8's charge, dest and ability_ticks columns; use an engine "
                "that sends them, or leave unit_actions off."
            )
        if e.kind in TOWER_KINDS:
            continue
        side = 0 if e.team == team else 1
        key = side * plane + cell
        c = min(e.charge, 1000)
        if c > charge.get(key, 0):
            charge[key] = c
        t = max(e.ability_ticks, 0)
        if t > ticks.get(key, 0):
            ticks[key] = t
        if status:
            for bit, p in bits:
                if status & bit:
                    counted.append((p + side) * plane + cell)
        if e.dest_x >= 0 and e.dest_y >= 0:
            counted.append((12 + side) * plane + _clamped_cell(arena, team, e.dest_x, e.dest_y))
    out = _planes_from(arena, planes, counted)
    flat = out.reshape(-1)
    for key, c in charge.items():
        flat[key] = np.float32(c / 1000.0)
    for key, t in ticks.items():
        flat[8 * plane + key] = np.float32(min(t / ABILITY_TICKS_SCALE, 1.0))
    return out


class UnitTrack:
    """Where one seat saw each unit, by uid, at its last two observations, for
    ``velocity_channels``: own-frame subtiles, as Python ints, so it saves with the memory.

    One per seat, because the env builds both seats from one builder on every state: a track
    shared by the seats would measure Blue's step against Red's view of the same state.
    ``see`` keeps the previous observation when the tick moved on, keeps it on a rebuild of
    the same tick (so a rebuild, and the first build after a resume, read the same motion), and
    forgets it when the tick went back (a new battle on a builder nobody reset). A uid is never
    reused within a battle, so a new uid is a new unit and has no motion yet.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tick = -1
        self.at: dict[int, tuple[int, int]] = {}
        self.prev_tick = -1
        self.prev: dict[int, tuple[int, int]] = {}

    def see(self, state: BattleState, team: int, arena: Arena) -> None:
        if self.tick >= 0 and state.tick > self.tick:
            self.prev_tick, self.prev = self.tick, self.at
        elif self.tick < 0 or state.tick < self.tick:
            self.prev_tick, self.prev = -1, {}
        self.tick = state.tick
        self.at = {
            e.uid: to_own(arena, team, e.x, e.y)
            for e in state.entities
            if e.kind not in TOWER_KINDS
        }


def velocity_channels(
    entities: Sequence[EntityState], team: int, arena: Arena, track: UnitTrack
) -> np.ndarray:
    """float32 [8, tiles_y, tiles_x], seen by ``team``: ``VELOCITY_SPATIAL_CHANNELS``.

    For each unit ``track`` saw at the seat's previous observation: its own-frame displacement
    since then, scaled from the real tick gap to ``VELOCITY_TICKS`` ticks, in whole thousandths
    of a tile (rounded half away from zero, so both seats round alike), each axis clipped to
    ``VELOCITY_CLIP_MILLI``, added to the plane of its sign at the unit's tile now. Integer
    sums, written once as thousandths, so every value is stored exactly. Module-level for plants.
    """
    planes = len(VELOCITY_SPATIAL_CHANNELS)
    plane = arena.tiles_y * arena.tiles_x
    out = np.zeros((planes, arena.tiles_y, arena.tiles_x), dtype=np.float32)
    gap = track.tick - track.prev_tick
    if track.prev_tick < 0 or gap <= 0:
        return out
    den = gap * arena.subtile
    sums: dict[int, int] = {}
    for e, cell in zip(entities, _entity_cells(entities, team, arena), strict=True):
        then = track.prev.get(e.uid)
        now = track.at.get(e.uid)
        if then is None or now is None or e.kind in TOWER_KINDS:
            continue
        side = 0 if e.team == team else 1
        for axis in (0, 1):
            num = (now[axis] - then[axis]) * VELOCITY_TICKS * 1000
            q = min((2 * abs(num) + den) // (2 * den), VELOCITY_CLIP_MILLI)
            if q == 0:
                continue
            key = (4 * axis + (0 if num > 0 else 2) + side) * plane + cell
            sums[key] = sums.get(key, 0) + q
    flat = out.reshape(-1)
    for key, s in sums.items():
        flat[key] = np.float32(min(s, int(SPATIAL_CLIP) * 1000)) / np.float32(1000)
    return out


class SpellAimClock:
    """When each enemy spell's target became readable, from what a player sees.

    The client never draws an enemy spell's target. A thrown spell (FLIGHT) shows it through its
    arc once it has flown for a while, so its target counts as seen ``after_ticks`` ticks after it
    STARTS MOVING (not after the throw: a Goblin Barrel sits a while first). A spell seen while it
    still waits (``delay_ticks`` > 0) starts moving at that tick plus its delay, exactly. One first
    seen already moving is dated at that sight, which can only show its target later than a player
    knew it, never sooner. A rolling spell's path is drawn on the ground and an area spell sits on
    its target, so those count from the first sight.

    ``after_ticks`` 0 is no delay at all: every target from the first tick its spell exists,
    a thrown spell still waiting to move included.

    An engine that reports ``SpellState.ticks_flown`` (RoyaleSim 0.1.4 on) is read from that,
    exactly and per spell object. For an older one the clock below dates each spell by sight:
    a spell has no id in ``BattleState``, so it is keyed by (team, card, target), which a flight
    keeps, and same-aim waves (Arrows' three) share one date, the last wave's.
    """

    def __init__(self, after_ticks: int) -> None:
        self.after_ticks = after_ticks
        self.starts: dict[tuple[int, int, int, int], int] = {}
        self.tick = -1

    def reset(self) -> None:
        self.starts.clear()
        self.tick = -1

    def see(self, state: BattleState) -> None:
        if state.tick == self.tick:
            return
        self.tick = state.tick
        live = set()
        for s in state.spells:
            if s.motion != SpellMotion.FLIGHT:
                continue
            key = (s.team, s.card_id, s.aim_x, s.aim_y)
            live.add(key)
            if s.delay_ticks > 0:
                self.starts[key] = state.tick + s.delay_ticks
            else:
                self.starts.setdefault(key, state.tick)
        for key in list(self.starts):
            if key not in live:
                del self.starts[key]

    def readable(self, s: SpellState, tick: int) -> bool:
        if s.motion != SpellMotion.FLIGHT or self.after_ticks == 0:
            # k = 0 asks for no delay at all: every aim from the first tick the spell exists,
            # a thrown spell still waiting to move included.
            return True
        if s.ticks_flown >= 0:
            # The engine says how long it has flown (RoyaleSim 0.1.4 on): exact, per spell
            # object, so nothing is dated by sight and same-aim waves are not merged.
            return s.delay_ticks == 0 and s.ticks_flown >= self.after_ticks
        start = self.starts.get((s.team, s.card_id, s.aim_x, s.aim_y))
        return start is not None and s.delay_ticks == 0 and tick - start >= self.after_ticks


def seen_aim_plane(
    state: BattleState, team: int, arena: Arena, clock: SpellAimClock
) -> np.ndarray:
    """float32 [tiles_y, tiles_x], seen by ``team``: the ENEMY's spells counted at their landing
    tile once ``clock`` says a player could read it. Module-level so a test can plant a defect."""
    out = np.zeros((arena.tiles_y, arena.tiles_x), dtype=np.float32)
    for s in state.spells:
        if s.team != team and clock.readable(s, state.tick):
            ty, tx = _tile(arena, team, s.aim_x, s.aim_y)
            out[ty, tx] += 1
    return out


#: ``card_ids`` value for a tile nothing stands on.
CARD_ID_EMPTY = 0
#: ``card_ids`` value for a crown tower, the only entity class that carries no card. Kept
#: apart from EMPTY so that 0 never means both "empty ground" and "a tower stands here" --
#: which also makes a destroyed tower's tile read as genuinely empty.
CARD_ID_TOWER = 1
#: A catalogue card id ``c`` is written as ``CARD_ID_OFFSET + c``.
CARD_ID_OFFSET = 2
TOWER_KINDS = (EntityKind.KING_TOWER, EntityKind.PRINCESS_TOWER)


def card_id_planes(
    entities: Sequence[EntityState], team: int, arena: Arena, num_cards: int
) -> np.ndarray:
    """uint8 [2, tiles_y, tiles_x], seen by ``team``: plane 0 own, plane 1 enemy.

    Which CARD occupies each tile, which the float ``spatial`` planes cannot say: they
    count troops and sum hp, so a Giant and a Knight on one tile look alike
    (docs/observation-spec.md 3b; decision D2). Tiles are the same own-frame centre tiles
    ``entity_channels`` uses, so the two line up cell for cell.

    TIES GO TO THE LOWEST UID, and that is not cosmetic. ``BattleState.entities`` is not in
    uid order -- a live battle gives [0, 2, 4, 1, 3, 5] -- so "whichever comes first" would
    make a plane a function of iteration order, and two runs of one seed could differ. A
    uid is unique for a whole battle and never reused.

    Spells in flight never appear: ``BattleState.spells`` is a separate list, so a live
    spell has no entity and no tile. Units a spell releases do appear, under the releasing
    spell's catalogue id, because that is what the engine reports for them.

    Module-level so a test can plant a defect in it.
    """
    out = np.zeros((2, arena.tiles_y, arena.tiles_x), dtype=np.uint8)
    plane = arena.tiles_y * arena.tiles_x
    held: dict[int, int] = {}
    cells = _entity_cells(entities, team, arena)
    for e, cell in sorted(zip(entities, cells, strict=True), key=lambda pair: pair[0].uid):
        key = (0 if e.team == team else plane) + cell
        if key in held:
            continue  # a lower uid already holds this tile
        if e.kind in TOWER_KINDS:
            held[key] = CARD_ID_TOWER
        elif 0 <= e.card_id < num_cards:
            held[key] = CARD_ID_OFFSET + e.card_id
        else:
            # Writing it anyway would put an id outside the declared vocabulary into an
            # embedding lookup, or fold an unknown entity into "tower". Neither is a value.
            raise ValueError(
                f"entity uid {e.uid} (kind {e.kind}) has card_id {e.card_id}, outside the "
                f"{num_cards}-card catalogue, and is not a crown tower, so card_ids has no "
                "index for it"
            )
    if held:
        out.reshape(-1)[list(held)] = list(held.values())
    return out


#: ``unit_ids`` value for a tile nothing stands on. A unit type ``u`` (an index into
#: ``Engine.unit_types()``, crown towers included) is written as ``UNIT_ID_OFFSET + u``.
UNIT_ID_EMPTY = 0
UNIT_ID_OFFSET = 1

#: Rows of the game's characters table that are ONE unit to a player: the same look, stats and
#: behaviour, and only the producer differs (which ``card_ids`` keeps when
#: ``card_identity=True``), or a timing no player reads off the unit
#: (``SAME_UNIT_ALIAS_DIFFERENCES``). With ``SpatialObsBuilder(unit_aliases=SAME_UNIT_ALIASES)``
#: each is written as its base type; off by default. tests/test_unit_ids.py checks that every
#: pair is still identical in the engine's card table outside its declared differences, and
#: that no calibration value names one row of a pair without the other, so a data build that
#: splits one fails rather than mixing two units. Evolution rows stay apart where their
#: behaviour differs outside the stats. The evolved Goblin Cage's brawler is merged: it is a
#: plain brawler in behaviour, the engine plays it at the plain one's hp from royalesim 0.1.20
#: (it had less in 0.1.17), and its STATUS_EVOLVED bit still says it is the evolved one.
#: Deliberately NOT merged: BarrelGoblin, the Goblin Barrel's goblins on the 16.635 table (the
#: default since royalesim 0.1.65; the 15.535 table plays them as Goblin). Its row differs from
#: Goblin only by load time, but a barrel's goblins land at its target, which a player reads as a
#: different event from a goblin deploy, and merging it would move the unit ids every
#: observation on that table has shown. Revisit only with a release that breaks observations.
SAME_UNIT_ALIASES: Mapping[str, str] = MappingProxyType({
    "Graveyard_rework_Skeleton": "Skeleton",
    "SkeletonKingSkeleton": "Skeleton",
    "GoblinCurseGoblin": "Goblin",
    "Goblin_Stab": "Goblin",
    "SpearGoblin_Dummy": "SpearGoblin",
    "GoblinCage_EV1_GoblinBrawler": "GoblinBrawler",
    "DeliveryRecruit": "Recruit",
    "TriWizard": "Wizard",
    "Ghost_EV1_Summon_Right": "Ghost_EV1_Summon_Left",
    "ThreeMusketeer_Rework_Character_2": "ThreeMusketeer_Rework_Character_1",
    "ThreeMusketeer_Rework_Character_3": "ThreeMusketeer_Rework_Character_1",
})

#: The fields on which an alias in ``SAME_UNIT_ALIASES`` differs from its base in the card
#: table, and why a player still sees one unit. What the alias drops is kept elsewhere or too
#: small to read:
#: - Goblin_Stab (the Goblins card's and the Goblin Gang's goblins): ``load_time_ms`` 500 against
#:   the Goblin Barrel's and Goblin Drill's 700, so the first stab after a target comes in
#:   reach lands 200 ms later, with the same cadence after it. Same sprite. No card makes both
#:   rows, so ``card_ids`` keeps the difference.
#: - SpearGoblin_Dummy (the Goblin Hut's waves): ``deploy_time_ms`` 500 against 1000. Same
#:   sprite; the deploy itself is in the observation (``deploy_ticks``, the deploying planes).
#: - ThreeMusketeer_Rework_Character_2: ``load_time_ms`` 650 against 700, its first shot one
#:   tick later. The three Musketeers come from one card and show one stat block; the game
#:   draws them in three sprite variants, which ``_3`` (equal stats) already merged.
#: - TriWizard (the Tri-Wizards' Wizard): ``load_time_ms`` 1000 against the Wizard's 900 on the
#:   16.635 table, the default since royalesim 0.1.65 (equal on the 15.535 one): its first shot
#:   after a target comes in reach lands 100 ms later, the same cadence after it. Same sprite,
#:   and ``card_ids`` keeps which card made it.
SAME_UNIT_ALIAS_DIFFERENCES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "Goblin_Stab": ("load_time_ms",),
    "SpearGoblin_Dummy": ("deploy_time_ms",),
    "ThreeMusketeer_Rework_Character_2": ("load_time_ms",),
    "TriWizard": ("load_time_ms",),
})


def unit_id_planes(
    entities: Sequence[EntityState],
    team: int,
    arena: Arena,
    num_units: int,
    lookup: np.ndarray | None = None,
) -> np.ndarray:
    """uint8 [2, tiles_y, tiles_x], seen by ``team``: plane 0 own, plane 1 enemy.

    Which UNIT TYPE stands on each tile (``EntityState.unit_type``, the game's characters row),
    where ``card_ids`` says which CARD produced it. A summon carries its producer's card id, so
    the Witch's skeletons read "Witch" there and "Skeleton" here, as Tombstone's do: one type
    under every producer, and the producer kept beside it. A summon the game's data gives a row
    of its own (the Graveyard's skeleton) keeps that row unless ``lookup`` maps it to its base
    (``SAME_UNIT_ALIASES``, ``SpatialObsBuilder(unit_aliases=...)``).

    Ties go to the lowest uid, as in ``card_id_planes``, so the two planes describe the same
    entity cell for cell. An entity whose type is not said (-1) or lies outside the vocabulary
    is refused: either would be drawn as some other type. Module-level so a test can plant a
    defect in it.
    """
    out = np.zeros((2, arena.tiles_y, arena.tiles_x), dtype=np.uint8)
    plane = arena.tiles_y * arena.tiles_x
    held: dict[int, int] = {}
    cells = _entity_cells(entities, team, arena)
    for e, cell in sorted(zip(entities, cells, strict=True), key=lambda pair: pair[0].uid):
        key = (0 if e.team == team else plane) + cell
        if key in held:
            continue  # a lower uid already holds this tile
        if not 0 <= e.unit_type < num_units:
            raise ValueError(
                f"entity uid {e.uid} (kind {e.kind}, card {e.card_id}) has unit_type "
                f"{e.unit_type}, outside the {num_units}-type vocabulary"
                + (" (-1: the engine does not say it)" if e.unit_type == -1 else "")
                + ", so unit_ids has no index for it"
            )
        u = int(lookup[e.unit_type]) if lookup is not None else e.unit_type
        held[key] = UNIT_ID_OFFSET + u
    if held:
        out.reshape(-1)[list(held)] = list(held.values())
    return out



def unit_vocabulary(
    names: Sequence[str],
    aliases: Mapping[str, str] | None,
    said: Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray | None]:
    """The ``unit_ids`` vocabulary under ``aliases``, and the engine-index -> vocabulary-index
    lookup (None where it is the identity). An aliased name is written as its base and drops out
    of the vocabulary; the rest keep the order of ``names``. Refuses, by name, an alias or a base
    ``names`` does not have, a base that is itself an alias (a chain) and a name aliased to
    itself.

    ``said``: the engine's own unit types, when ``names`` is a PINNED vocabulary
    (``SpatialObsBuilder(unit_names=...)``) that may hold more, in any order. Each said type
    then maps to its place in the pin by name, and one the pin lacks is refused. None, or the
    same list, means ``names`` is the engine's list itself."""
    if said is not None and list(said) != list(names):
        return _pinned_unit_vocabulary(names, aliases or {}, said)
    if not aliases:
        return list(names), None
    known = set(names)
    for alias, base in aliases.items():
        for name in (alias, base):
            if name not in known:
                raise ValueError(
                    f"unit_aliases names {name!r}, which this engine's unit types lack"
                )
        if alias == base:
            raise ValueError(f"unit_aliases maps {alias!r} to itself")
        if base in aliases:
            raise ValueError(
                f"unit_aliases makes a chain: {alias!r} -> {base!r} -> {aliases[base]!r}; "
                "map each alias straight to its base"
            )
    vocab = [n for n in names if n not in aliases]
    at = {n: i for i, n in enumerate(vocab)}
    lookup = np.array([at[aliases.get(n, n)] for n in names], dtype=np.int64)
    return vocab, lookup


def _pinned_unit_vocabulary(
    pinned: Sequence[str], aliases: Mapping[str, str], said: Sequence[str]
) -> tuple[list[str], np.ndarray]:
    """``unit_vocabulary`` for a pin that is not the engine's list: the vocabulary is the pin's,
    and the lookup takes each engine index to its pinned place by name."""
    seen: set[str] = set()
    for name in pinned:
        if name in seen:
            raise ValueError(f"unit_names names {name!r} twice; each unit type needs one id")
        seen.add(name)
    missing = [n for n in said if n not in seen]
    if missing:
        raise ValueError(
            f"unit_ids is pinned to {len(pinned)} unit names, and this engine says "
            f"{len(missing)} it lacks: {missing[:6]}. They would have no id the checkpoint "
            "learned. Add them to the pin (append, so no pinned id moves), or use the "
            "engine's vocabulary."
        )
    for alias, base in aliases.items():
        for name in (alias, base):
            if name not in seen:
                raise ValueError(f"unit_aliases names {name!r}, which the pinned unit_names lack")
        if alias == base:
            raise ValueError(f"unit_aliases maps {alias!r} to itself")
        if base in aliases:
            raise ValueError(
                f"unit_aliases makes a chain: {alias!r} -> {base!r} -> {aliases[base]!r}; "
                "map each alias straight to its base"
            )
    vocab = [n for n in pinned if n not in aliases]
    at = {n: i for i, n in enumerate(vocab)}
    lookup = np.array([at[aliases.get(n, n)] for n in said], dtype=np.int64)
    return vocab, lookup


def unit_ids_digest(names: Sequence[str], aliases: Mapping[str, str] | None) -> str:
    """16 hex digits naming the ``unit_ids`` vocabulary: the engine's unit names and the aliases
    applied to them. Two observations whose digests differ number their units differently."""
    blob = json.dumps(
        {"names": list(names), "aliases": sorted((aliases or {}).items())},
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

def buff_vocabulary(
    kinds: Sequence[str], pinned: Sequence[str] | None = None
) -> tuple[list[str], dict[str, int]]:
    """The ``entity_buffs`` vocabulary, and the id each of the engine's buff kinds writes.

    ``kinds``: the engine's ``buff_kinds()``. A kind can be a '|' group of buff rows the engine
    treats alike (identical values and death unit in the card table, and from royalesim 0.1.67
    named alike by every ignore list), so the vocabulary holds MEMBERS, one name per buff row: the
    members sorted, or ``pinned`` (``EntityListObsBuilder(buff_names=...)``), which may hold more
    names, in any order. A kind's id is 1 + the vocabulary place of whichever of its members
    comes first there (0 is "no buff"), so a pin stays valid when a later card table groups
    or splits rows. Refuses, by name, a member the pin lacks and a name pinned twice."""
    members = sorted({m for kind in kinds for m in kind.split("|")})
    names = list(pinned) if pinned is not None else members
    at: dict[str, int] = {}
    for i, name in enumerate(names):
        if name in at:
            raise ValueError(f"buff_names names {name!r} twice; each buff needs one id")
        at[name] = i
    missing = [m for m in members if m not in at]
    if missing:
        raise ValueError(
            f"unit_buffs is pinned to {len(names)} buff names, and this engine's buff kinds "
            f"have {len(missing)} it lacks: {missing[:6]}. They would have no id the "
            "checkpoint learned. Add them to the pin (append, so no pinned id moves), or use "
            "the engine's vocabulary."
        )
    ids = {kind: 1 + min(at[m] for m in kind.split("|")) for kind in kinds}
    return names, ids


#: The ``spell_ids`` planes, in order (``SpatialObsBuilder(spell_identity=True)``).
SPELL_ID_PLANES = ("own_at", "enemy_at", "own_aim", "enemy_aim_seen")
#: The planes ``SpatialObsBuilder(effect_identity=True)`` appends to ``spell_ids``: the same four
#: for the objects a troop's or a building's units left, which then leave the first four.
EFFECT_ID_PLANES = ("own_effect_at", "enemy_effect_at", "own_effect_aim", "enemy_effect_aim_seen")


def spell_id_planes(
    state: BattleState,
    team: int,
    arena: Arena,
    num_cards: int,
    clock: SpellAimClock,
    effects: frozenset[int] | None = None,
) -> np.ndarray:
    """uint8 [4, tiles_y, tiles_x], seen by ``team``: which card made each live spell object,
    in the ``card_ids`` vocabulary (``CARD_ID_OFFSET`` + catalogue id, ``CARD_ID_EMPTY`` for
    none). Not only spell cards: the engine's spell objects include the effects troops and
    buildings leave (the Evo Firecracker's fireworks, the Evo Cannon's barrage, death bombs,
    deploy blows, hero abilities), under the producer's base card id.

    Planes ``SPELL_ID_PLANES``: own, then enemy spells at the tile of their current centre;
    own spells at their aim tile; enemy spells at their aim tile once ``clock`` says a player
    could read it (the rule of ``enemy_spell_aim_seen``). The aim is the landing point, the
    roll's end, or the centre itself for a spell that sits where it acts.

    ``effects``: the card ids whose objects are effects their units left (every card that is
    not a spell card). Given, the output has 8 planes: an object of one of these cards goes to
    ``EFFECT_ID_PLANES`` (planes 4-7, the same order) and out of the first four, so a cast
    Fireball and an Evo Cannon's bombs are separate inputs.

    A spell has no uid, so TWO ON ONE TILE OF ONE PLANE KEEP THE LOWER ID: a function of the
    spell set, not of the list order. Module-level so a test can plant a defect in it.
    """
    planes = len(SPELL_ID_PLANES) + (len(EFFECT_ID_PLANES) if effects is not None else 0)
    out = np.zeros((planes, arena.tiles_y, arena.tiles_x), dtype=np.uint8)
    for sp in state.spells:
        if not 0 <= sp.card_id < num_cards:
            raise ValueError(
                f"a spell has card_id {sp.card_id}, outside the {num_cards}-card catalogue, "
                "so spell_ids has no index for it"
            )
        value = CARD_ID_OFFSET + sp.card_id
        side = 0 if sp.team == team else 1
        base = len(SPELL_ID_PLANES) if effects is not None and sp.card_id in effects else 0
        cells = [(base + side, _tile(arena, team, sp.x, sp.y))]
        if side == 0 or clock.readable(sp, state.tick):
            cells.append((base + 2 + side, _tile(arena, team, sp.aim_x, sp.aim_y)))
        for plane, (ty, tx) in cells:
            held = out[plane, ty, tx]
            if held == CARD_ID_EMPTY or value < held:
                out[plane, ty, tx] = value
    return out


class SpatialObsBuilder(ObsBuilder):
    """Dict(spatial [C, 32, 18], mask_planes [4, 32, 18], vector [V], action_mask [A]).

    Entities are rasterised by the tile containing their centre in the own frame
    (``x_own // SUBTILE``, clamped). ``channel_names()`` lists the channels;
    ``spatial_channels(reveal)`` is the same list with each channel's meaning.

    ``card_identity=True`` (D2; OFF by default) adds two things, as one switch because
    they are one change to what a network sees: a ``card_ids`` key, uint8 [2, 32, 18],
    naming the card on each tile (``card_id_planes``), and ``enemy_last_card`` in the
    vector. It is its OWN key and not a channel of ``spatial``, because ``spatial`` is a
    float Box: a learner's codec stores a float box as a scaled half, a card id comes
    back as 6.997, and ``.long()`` reads card 6 with nothing failing.

    THE VOCABULARY SIZE is ``num_cards + 2`` from the LOADED table, and it is published
    as the ``card_ids`` Box's upper bound plus one, so a network sizes its embedding from
    ``observation_space["card_ids"].high.max() + 1`` at construction.

    CATALOGUE IDS ARE POSITIONAL: making one more card loadable renumbers every later id,
    and an embedding indexed by them would read a different game from the same checkpoint
    with nothing failing. So ``config()`` records the card NAMES in order, and a builder
    constructed with ``card_names`` REFUSES to bind to an engine whose catalogue differs.
    """

    def __init__(
        self,
        reveal: Reveal | None = None,
        calibration: Calibration | None = None,
        card_identity: bool = False,
        card_names: Sequence[str] | None = None,
        evolutions: bool = False,
        evolution_progress: bool = False,
        spell_aim_after_ticks: int | None = None,
        heroes: bool = False,
        spell_identity: bool = False,
        effect_identity: bool = False,
        unit_status: bool = False,
        card_status: bool = False,
        unit_actions: bool = False,
        unit_identity: bool = False,
        unit_names: Sequence[str] | None = None,
        unit_aliases: Mapping[str, str] | None = None,
        button_index: bool = False,
        enemy_queue: bool = False,
        elixir_income: bool = False,
        unit_velocity: bool = False,
        own_button_pending: bool = False,
        own_waiting_plays: bool = False,
        enemy_card_cycle: bool = False,
    ) -> None:
        super().__init__(reveal, calibration)
        self.own_button_pending = bool(own_button_pending)
        self.own_waiting_plays = bool(own_waiting_plays)
        self.enemy_card_cycle = bool(enemy_card_cycle)
        self.unit_velocity = bool(unit_velocity)
        # One track per seat (UnitTrack): both seats are built from this builder on each state.
        self._tracks = {t: UnitTrack() for t in TEAMS} if self.unit_velocity else None
        self.button_index = bool(button_index)
        self.enemy_queue = bool(enemy_queue)
        self.elixir_income = bool(elixir_income)
        self.card_status = bool(card_status)
        self.unit_actions = bool(unit_actions)
        self.card_identity = bool(card_identity)
        self.heroes = bool(heroes)
        self.unit_status = bool(unit_status)
        if spell_identity and not self.card_identity:
            raise ValueError(
                "spell_identity needs card_identity=True: spell_ids holds ids in the card_ids "
                "vocabulary, which only exists (and is pinned by card_names) with it"
            )
        if spell_identity and spell_aim_after_ticks is None:
            raise ValueError(
                "spell_identity needs spell_aim_after_ticks: its enemy aim plane shows a "
                "target only once a player could read it, by that rule"
            )
        self.spell_identity = bool(spell_identity)
        if effect_identity and not self.spell_identity:
            raise ValueError(
                "effect_identity needs spell_identity=True: it splits spell_ids' objects into "
                "spell cards' and the effects troops and buildings leave"
            )
        self.effect_identity = bool(effect_identity)
        self._effect_cards: frozenset[int] | None = None
        self.enemy_last_card = self.card_identity
        if spell_aim_after_ticks is not None and (
            not isinstance(spell_aim_after_ticks, int) or spell_aim_after_ticks < 0
        ):
            raise ValueError(
                f"spell_aim_after_ticks is {spell_aim_after_ticks!r}: ticks of flight, 0 or more"
            )
        self.spell_aim_after_ticks = spell_aim_after_ticks
        self._aim_clock = (
            SpellAimClock(spell_aim_after_ticks) if spell_aim_after_ticks is not None else None
        )
        if evolution_progress and not evolutions:
            raise ValueError("evolution_progress needs evolutions=True: it extends those fields")
        self.evolutions = bool(evolutions)
        self.evolution_progress = bool(evolution_progress)
        if card_names is not None and not self.card_identity:
            raise ValueError(
                "card_names pins the card_ids vocabulary, which only exists with "
                "card_identity=True"
            )
        self._pinned_card_names = list(card_names) if card_names is not None else None
        self.unit_identity = bool(unit_identity)
        if unit_names is not None and not self.unit_identity:
            raise ValueError(
                "unit_names pins the unit_ids vocabulary, which only exists with "
                "unit_identity=True"
            )
        self._pinned_unit_names = list(unit_names) if unit_names is not None else None
        if unit_aliases is not None and not self.unit_identity:
            raise ValueError(
                "unit_aliases merges unit_ids types, which only exist with unit_identity=True"
            )
        self.unit_aliases = dict(sorted(unit_aliases.items())) if unit_aliases else None

    def _check_card_names(self) -> list[str]:
        """The catalogue's names, or a refusal if they are not the ones pinned."""
        names = [c.name for c in self.cards]
        pinned = self._pinned_card_names
        if pinned is not None and pinned != names:
            i = next(
                (k for k, (a, b) in enumerate(zip(pinned, names, strict=False)) if a != b),
                min(len(pinned), len(names)),
            )
            was = pinned[i] if i < len(pinned) else "<end>"
            now = names[i] if i < len(names) else "<end>"
            raise ValueError(
                f"card_ids was built for a catalogue that has {was!r} at id {i}; this "
                f"engine has {now!r} there ({len(pinned)} pinned names, {len(names)} "
                "loaded). Catalogue ids are positional, so every card_ids value from here "
                "on would name a different card than the checkpoint learned. Refusing "
                "rather than reinterpreting."
            )
        return names

    def _check_unit_names(self, engine: Engine) -> tuple[list[str], list[str]]:
        """The ``unit_ids`` names (the pin, else the engine's) and the engine's own unit types,
        or a refusal when the engine says none. A pin may hold more names than the engine, in
        any order: ids come from the pin by name (``unit_vocabulary``), which refuses a type
        the pin lacks."""
        said = getattr(engine, "unit_types", None)
        names = said() if callable(said) else None
        if names is None:
            raise ValueError(
                f"unit_identity=True needs each unit's type, and {type(engine).__name__} does "
                "not say a unit type vocabulary (Engine.unit_types(), royalesim 0.1.17 on). "
                "Use an engine that says it, or leave unit_identity off."
            )
        pinned = self._pinned_unit_names
        return (list(pinned) if pinned is not None else list(names)), list(names)

    def bind(self, engine: Engine, action_parser: ActionParser) -> None:
        super().bind(engine, action_parser)
        a = self.arena
        self.channels = spatial_channels(
            self.reveal,
            self.evolutions,
            self.spell_aim_after_ticks is not None,
            self.heroes,
            self.unit_status,
            self.unit_actions,
            self.unit_velocity,
        )
        self._channel_index = {name: i for i, (name, _) in enumerate(self.channels)}
        self.shape = (len(self.channels), a.tiles_y, a.tiles_x)
        h = a.half
        water = self.oracle.water.reshape(a.tiles_y, h, a.tiles_x, h).mean(axis=(1, 3))
        nodep = self.oracle.nodeploy.reshape(a.tiles_y, h, a.tiles_x, h).mean(axis=(1, 3))
        # Static channels in each team's own frame.
        self._static = [
            np.stack([water, nodep]).astype(np.float32),
            np.stack([water[::-1, ::-1], nodep[::-1, ::-1]]).astype(np.float32),
        ]
        # Which ``spell_channels`` row goes to which channel, resolved once at bind.
        self._spell_map = [
            (row, self._channel_index[name])
            for row, name in enumerate(SPELL_ROWS)
            if name in self._channel_index
        ]
        entries: dict[str, spaces.Space[Any]] = {
            "spatial": spaces.Box(0.0, SPATIAL_CLIP, shape=self.shape, dtype=np.float32),
            "vector": spaces.Box(0.0, 1.0, shape=(self.vec_size,), dtype=np.float32),
            **self._mask_space_entries(),
        }
        if self.card_identity:
            self.card_names = self._check_card_names()
            self.card_vocab = self.num_cards + CARD_ID_OFFSET
            top = int(np.iinfo(np.uint8).max)
            if self.card_vocab - 1 > top:
                raise ValueError(
                    f"card_ids needs {self.card_vocab} values for {self.num_cards} cards and "
                    f"uint8 holds {top + 1}. Widening the dtype is a storage decision for "
                    "every consumer of this key, so it is refused here rather than made "
                    "silently."
                )
            entries["card_ids"] = spaces.Box(
                0, self.card_vocab - 1, shape=(2, a.tiles_y, a.tiles_x), dtype=np.uint8
            )
            if self.spell_identity:
                if self.effect_identity:
                    # By the catalogue's own kind (card_is_spell): a Heal, a spell with a
                    # troop's placement, is still a spell card.
                    self._effect_cards = frozenset(
                        c.card_id for c in self.cards if not card_is_spell(c)
                    )
                planes = len(SPELL_ID_PLANES) + (
                    len(EFFECT_ID_PLANES) if self.effect_identity else 0
                )
                entries["spell_ids"] = spaces.Box(
                    0,
                    self.card_vocab - 1,
                    shape=(planes, a.tiles_y, a.tiles_x),
                    dtype=np.uint8,
                )
        if self.unit_identity:
            self.unit_names, said = self._check_unit_names(engine)
            # The engine's own types: the range of EntityState.unit_type, which the lookup maps
            # into the vocabulary (the pin's, when one holds more).
            self.num_units = len(said)
            self.unit_vocabulary, self._unit_lookup = unit_vocabulary(
                self.unit_names, self.unit_aliases, said
            )
            self.unit_ids_digest = unit_ids_digest(self.unit_names, self.unit_aliases)
            self.unit_vocab = len(self.unit_vocabulary) + UNIT_ID_OFFSET
            top = int(np.iinfo(np.uint8).max)
            if self.unit_vocab - 1 > top:
                # Name what made the vocabulary's size: a pin other than the engine's list, and
                # the aliased names it drops (both are in ``self.unit_names``).
                names = len(self.unit_vocabulary)
                listed = len(self.unit_names)
                made = []
                if self._pinned_unit_names is not None and self.unit_names != said:
                    made.append(f"{listed} pinned")
                if listed != names:
                    made.append(f"less {listed - names} aliased")
                note = f" ({', '.join(made)}; the engine says {self.num_units})" if made else ""
                raise ValueError(
                    f"unit_ids needs {self.unit_vocab} values for {names} unit names{note} and "
                    f"uint8 holds {top + 1}; widening the dtype is a storage decision for every "
                    "consumer of this key, so it is refused here rather than made silently"
                )
            entries["unit_ids"] = spaces.Box(
                0, self.unit_vocab - 1, shape=(2, a.tiles_y, a.tiles_x), dtype=np.uint8
            )
        self._space = spaces.Dict(entries)

    def reset(self, state: BattleState) -> None:
        super().reset(state)
        if self._aim_clock is not None:
            self._aim_clock.reset()

    def memory_state(self) -> dict[str, Any]:
        out = super().memory_state()
        clock = self._aim_clock
        out["aim_clock"] = None if clock is None else _attrs(clock, AIM_CLOCK_BOUND)
        return out

    def load_memory_state(self, parts: Mapping[str, Any]) -> None:
        clock, saved = self._aim_clock, parts.get("aim_clock")
        if clock is not None:
            if saved is None:
                raise ValueError(
                    "this builder dates the enemy's spells (spell_aim_after_ticks is set), and "
                    "the saved memory never did: it was saved by a builder without "
                    "spell_aim_after_ticks. Save the snapshot with the builder you train on."
                )
            _check_saved({0: clock}, {0: saved}, AIM_CLOCK_BOUND, "spell aim clock")
        super().load_memory_state(parts)
        if clock is not None:
            _restore({0: clock}, {0: saved})

    def channel_names(self) -> list[str]:
        return [name for name, _ in self.channels]

    def spatial_layout(self) -> tuple[tuple[str, bool], ...]:
        return tuple((name, name in STATIC_CHANNELS) for name, _ in self.channels)

    def observation_space(self) -> spaces.Dict:
        return self._space

    def _enemy_troop_zone(self, state: BattleState, viewer: int) -> np.ndarray:
        """Where the OPPONENT could put a troop now, in ``viewer``'s frame."""
        card = self._troop_probe
        a = self.arena
        if card is None:
            return np.zeros((a.tiles_y, a.tiles_x), dtype=np.float32)
        g = self.oracle.point_grid(state, 1 - viewer, card, 1)
        if viewer == RED:
            g = g[::-1, ::-1]
        return g.astype(np.float32)

    def build(self, state: BattleState, team: int, action_mask: np.ndarray) -> dict[str, Any]:
        sp = np.zeros(self.shape, dtype=np.float32)
        idx = self._channel_index
        # By keyword and only when said, so a stand-in with the old three arguments (a test's
        # plant) keeps working on an engine without the bit.
        held = {"grounded_said": True} if self.grounded_said else {}
        sp[:ENTITY_CHANNELS] = entity_channels(state.entities, team, self.arena, **held)
        sp[idx["water"] : idx["no_deploy"] + 1] = self._static[team]
        sp[idx["enemy_troop_zone"]] = self._enemy_troop_zone(state, team)
        rows = spell_channels(state, team, self.arena)
        for row, channel in self._spell_map:
            sp[channel] = rows[row]
        if self.evolutions:
            at = idx["own_evolved"]
            sp[at : at + 2] = evolved_channels(state.entities, team, self.arena)
        if self._aim_clock is not None:
            self._aim_clock.see(state)
            sp[idx["enemy_spell_aim_seen"]] = seen_aim_plane(
                state, team, self.arena, self._aim_clock
            )
        if self.heroes:
            at = idx["own_hero"]
            sp[at : at + 3] = hero_channels(state, team, self.arena, self.champion_ids)
        if self.unit_status:
            at = idx["own_shield"]
            sp[at : at + len(STATUS_SPATIAL_CHANNELS)] = status_channels(
                state.entities, team, self.arena
            )
        if self.unit_actions:
            at = idx["own_charge"]
            sp[at : at + len(ACTION_SPATIAL_CHANNELS)] = action_channels(state, team, self.arena)
        if self._tracks is not None:
            track = self._tracks[team]
            track.see(state, team, self.arena)
            at = idx["own_dx_plus"]
            sp[at : at + len(VELOCITY_SPATIAL_CHANNELS)] = velocity_channels(
                state.entities, team, self.arena, track
            )
        np.clip(sp, 0.0, SPATIAL_CLIP, out=sp)
        out: dict[str, Any] = {
            "spatial": sp,
            "vector": self._vector(state, team),
            **self._mask_entries(action_mask),
        }
        if self.card_identity:
            out["card_ids"] = card_id_planes(state.entities, team, self.arena, self.num_cards)
        if self.spell_identity:
            assert self._aim_clock is not None  # the constructor refuses it without one
            out["spell_ids"] = spell_id_planes(
                state, team, self.arena, self.num_cards, self._aim_clock, self._effect_cards
            )
        if self.unit_identity:
            out["unit_ids"] = unit_id_planes(
                state.entities, team, self.arena, self.num_units, self._unit_lookup
            )
        return out

    def config(self) -> dict[str, Any]:
        """Constructor state, including the card names the ``card_ids`` ids refer to."""
        out = super().config()
        if self.spell_aim_after_ticks is not None:
            out["spell_aim_after_ticks"] = self.spell_aim_after_ticks
        if self.evolutions:
            out["evolutions"] = True
        if self.evolution_progress:
            out["evolution_progress"] = True
        if self.heroes:
            out["heroes"] = True
        if self.spell_identity:
            out["spell_identity"] = True
        if self.effect_identity:
            out["effect_identity"] = True
        if self.unit_status:
            out["unit_status"] = True
        if self.card_status:
            out["card_status"] = True
        if self.unit_actions:
            out["unit_actions"] = True
        if self.button_index:
            out["button_index"] = True
        if self.enemy_queue:
            out["enemy_queue"] = True
        if self.elixir_income:
            out["elixir_income"] = True
        if self.unit_velocity:
            out["unit_velocity"] = True
        out.update(self._vector_config())
        if self.card_identity:
            out["card_identity"] = True
            names = getattr(self, "card_names", None) or self._pinned_card_names or []
            out["card_names"] = list(names)
        if self.unit_identity:
            out["unit_identity"] = True
            out["unit_names"] = list(
                getattr(self, "unit_names", None) or self._pinned_unit_names or []
            )
            if self.unit_aliases:
                out["unit_aliases"] = dict(self.unit_aliases)
        return out


# ---------------------------------------------------------------------------
# Entity-list builder (for attention / transformer policies)
# ---------------------------------------------------------------------------


def entity_row_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Sort key of an EntityListObsBuilder row: every field but the entity itself.
    Module-level so a test can plant a shorter six-field key back in."""
    return row[:-1]


# Which of the four motion bits each engine motion sets. A new motion maps onto an old
# bit, so a spells row keeps its width (a learner's network is sized by that width).
# FUSE reads as FLIGHT, not AREA: a Rage bottle's row (its centre, aim at the centre,
# delay = the fuse left) is otherwise the same row as the Rage area it releases in that
# area's last ticks, and "Rage starts in 10 ticks" would read as "Rage ends in 10 ticks".
# FLIGHT already means "acts at its aim after delay_ticks". STRIKES (Lightning) and
# SCHEDULED (the Graveyard) are each the only motion their card has, so the card tells
# them apart from any other area.
MOTION_BIT = {
    SpellMotion.FLIGHT: SpellMotion.FLIGHT,
    SpellMotion.AIRBORNE: SpellMotion.AIRBORNE,
    SpellMotion.ROLLING: SpellMotion.ROLLING,
    SpellMotion.AREA: SpellMotion.AREA,
    SpellMotion.PULSING: SpellMotion.AREA,
    SpellMotion.FUSE: SpellMotion.FLIGHT,
    SpellMotion.STRIKES: SpellMotion.AREA,
    SpellMotion.SCHEDULED: SpellMotion.AREA,
}


def spell_row_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Sort key of a ``spells`` row: every field but the spell itself (as entity rows).

    ``state.spells`` is in engine cast order, which is not seat-canonical. The row is
    built with the AIM POINT LAST, for the reason in ``EntityListObsBuilder``: an
    enemy spell's aim is hidden, and a key that ranks it before a visible field
    orders visible content by hidden data.
    """
    return row[:-1]


ENTITY_FEATURE_NAMES = (
    "present",
    "own",
    "enemy",
    "kind_troop",
    "kind_building",
    "kind_king",
    "kind_princess",
    "x_own",
    "y_own",
    "hp_frac",
    "hp_scaled",
    "radius",
    "flying",
    "deploying",
    "deploy_ticks",
    "stunned",
    "stun_ticks",
    "knockback",
)

#: Each APPENDED entity column an ``EntityListObsBuilder`` flag adds, after the card one-hot, as
#: (name, low, high), in the order the flags add them. Signed columns are [-1, 1]. Every flag is
#: off by default, so no existing column moves (2026-11-11).
ENTITY_EXTRA_COLUMNS: dict[str, tuple[tuple[str, float, float], ...]] = {
    # Motion since the seat's last observation (the velocity planes' UnitTrack), tiles per
    # VELOCITY_TICKS ticks / 3 (clipped there); has_prev 0 for a unit not seen last time.
    "unit_motion": (("has_prev", 0.0, 1.0), ("dx", -1.0, 1.0), ("dy", -1.0, 1.0)),
    # ln(1 + max_hp) / 16; shield hp / 1000 (clipped); the unit's current target, own-frame
    # offset in tiles / 10 (clipped), has_target 0 when it has none.
    "unit_stats": (
        ("log_max_hp", 0.0, 1.0),
        ("shield", 0.0, 1.0),
        ("has_target", 0.0, 1.0),
        ("target_dx", -1.0, 1.0),
        ("target_dy", -1.0, 1.0),
    ),
    # One column per status bit, in STATUS_BIT_NAMES order.
    "unit_status": tuple((f"status_{n}", 0.0, 1.0) for n in STATUS_BIT_NAMES),
    # charge permille / 1000; ability ticks left / ABILITY_TICKS_SCALE (clipped); the attack
    # phase one-hot (idle, windup, cooldown or firing); facing as an own-frame unit vector (0, 0
    # when the engine says none); a tunneller's landing point, own-frame offset in tiles / 20.
    "unit_actions": (
        ("charge", 0.0, 1.0),
        ("ability_ticks", 0.0, 1.0),
        ("attack_idle", 0.0, 1.0),
        ("attack_windup", 0.0, 1.0),
        ("attack_fire", 0.0, 1.0),
        ("facing_x", -1.0, 1.0),
        ("facing_y", -1.0, 1.0),
        ("has_dest", 0.0, 1.0),
        ("dest_dx", -1.0, 1.0),
        ("dest_dy", -1.0, 1.0),
    ),
    # Each buff slot's ms left / BUFF_MS_SCALE, the most time left first (ties: the lower id);
    # the slot's id is in the ``entity_buffs`` key at the same place.
    "unit_buffs": tuple((f"buff_left_{k}", 0.0, 1.0) for k in range(BUFF_SLOTS)),
    # The engine's extra values (protocol.ENTITY_EXTRA_FIELDS): a spawner's clock / 15 s and the
    # units its wave still has to put down / 8; the dash state one-hot (standing, dashing) and
    # its ticks / 20; (speed % - 100) / 100 and (hit speed % - 100) / 100 from buffs, so 0 is
    # unbuffed and -1 frozen (clipped); 1 while leaping the river.
    # spawn_speed_pct (royalesim 0.1.71 on) has no column: ``UNIT_EXTRAS_FIELDS``.
    "unit_extras": (
        ("spawn_clock", 0.0, 1.0),
        ("spawn_wave_left", 0.0, 1.0),
        ("dash_standing", 0.0, 1.0),
        ("dash_dashing", 0.0, 1.0),
        ("dash_ticks", 0.0, 1.0),
        ("speed", -1.0, 1.0),
        ("hit_speed", -1.0, 1.0),
        ("jumping", 0.0, 1.0),
    ),
}
#: The engine's extra unit values the ``unit_extras`` columns read: ``ENTITY_EXTRA_FIELDS`` up to
#: ``jumping``, which every engine that sends extras sends (royalesim 0.1.53 on).
#: ``EntityState.spawn_speed_pct`` (0.1.71 on) is decoded but no column reads it: the buffs that
#: set it are in ``unit_buffs``, and an older engine does not send it, so the columns, and the
#: rows' order, are the same on every engine that sends the rest.
UNIT_EXTRAS_FIELDS = ENTITY_EXTRA_FIELDS[: ENTITY_EXTRA_FIELDS.index("jumping") + 1]
TARGET_OFFSET_TILES = 10  # target_dx / target_dy saturate here
DEST_OFFSET_TILES = 20  # dest_dx / dest_dy saturate here

# Columns 9 and 10 hold the aim point of the VIEWER's own spells and are 0 on an
# enemy row; ``Reveal.enemy_spell_aim`` appends two more for the opponent's.
SPELL_FEATURE_NAMES = (
    "present",
    "own",
    "enemy",
    "motion_flight",
    "motion_airborne",
    "motion_rolling",
    "motion_area",
    "x_own",
    "y_own",
    "own_aim_x_own",
    "own_aim_y_own",
    "delay_ticks",
    "roll_progress",
    "hits",
)


class EntityListObsBuilder(ObsBuilder):
    """Dict(entities [N, F], spells [M, S], mask_planes, vector [V], action_mask [A]).

    Per-entity features (F = 18 + num_cards + 1), named by ``ENTITY_FEATURE_NAMES``:
        0 present, 1 own, 2 enemy, 3..6 kind one-hot (troop, building, king, princess),
        7 x_own / width, 8 y_own / height, 9 hp / max_hp, 10 hp / 1000 (clipped to 1),
        11 radius / tile, 12 flying, 13 deploying, 14 deploy_ticks / 100 (clipped),
        15 stunned, 16 stun_ticks / 100 (clipped), 17 knockback slide in progress,
        18.. card one-hot (last index = crown tower / no card). A unit a spell
        released (Goblin Barrel's Goblins) carries that spell's card.
    Rows are sorted canonically by ``entity_row_key``: (enemy, y_own, x_own, kind,
    card, hp, max_hp, radius, flying, deploy_ticks, stun_ticks, knockback_ticks, then
    every value an appended column is built from) -- EVERY entity field a row is built
    from, so two rows that tie are identical and the order is seat-invariant whatever
    order the engine listed them in. A shorter key -- (enemy, y_own, x_own, kind, card,
    hp) -- leaves stacked twins that differ only in deploy_ticks in engine list order.
    Entities beyond ``max_entities`` are dropped in that order; how many were dropped at
    the last build of each seat is ``entities_dropped[team]`` (and spells,
    ``spells_dropped``), so size ``max_entities`` generously and watch it.

    APPENDED COLUMNS, each behind its own flag, off by default, after the card one-hot
    (``ENTITY_EXTRA_COLUMNS`` names them and their bounds; signed ones are [-1, 1], and the
    Box carries each column's own bounds):
        ``unit_motion``: has_prev, dx, dy, the velocity planes' motion per unit (it keeps
        one ``UnitTrack`` per seat, saved with a snapshot);
        ``unit_stats``: log_max_hp, shield, has_target, target_dx, target_dy;
        ``unit_status``: one column per status bit (``STATUS_BIT_NAMES``);
        ``unit_actions``: charge, ability_ticks, the attack phase one-hot, facing_x/_y,
        has_dest, dest_dx/_dy;
        ``unit_buffs``: buff_left_0 .. buff_left_5, each buff slot's time left, the most first;
        the slots' ids are the ``entity_buffs`` key [N, BUFF_SLOTS] (uint8, 0 for an empty
        slot), from the vocabulary ``buff_vocabulary`` builds of the engine's ``buff_kinds()``
        or pinned with ``buff_names``. Buffs past BUFF_SLOTS on a unit are dropped (the least
        time left), counted in ``buffs_dropped[team]``;
        ``unit_extras``: spawn_clock, spawn_wave_left, dash_standing, dash_dashing,
        dash_ticks, speed, hit_speed, jumping, from the engine's extra unit values, which the
        builder asks the engine for when it binds (``RustEngine.set_entity_extras``).
    ``unit_stats``, ``unit_status``, ``unit_actions``, ``unit_buffs`` and ``unit_extras`` read
    values MockEngine does not report, and refuse an engine that says none (status bits -1,
    no buff kinds, extras -1), rather than write zeros that read as "no target", "no status",
    "idle", "no buff".

    Live spell objects, ``spells`` [max_spells, S] (S = 14 + num_cards), named by
    ``SPELL_FEATURE_NAMES``:
        0 present, 1 own, 2 enemy, 3..6 motion one-hot (flight, airborne, rolling,
        area; ``MOTION_BIT`` maps every engine motion onto these four: a fuse sets
        flight, and pulsing, strikes and scheduled set area; a motion code it does not
        name is refused, on every row and not only the kept ones), 7 x_own / width,
        8 y_own / height, 9 and 10 the aim point of YOUR spells (0 on an enemy row),
        11 delay_ticks / 100 (clipped; a pulsing area's life left, a fuse's time left),
        12 travelled /
        length (0 when length is 0), 13 hits / 16 (clipped), 14.. card one-hot, and
        then two APPENDED columns under ``Reveal.enemy_spell_aim`` holding the
        opponent's aim point. Rows past ``max_spells`` are dropped in sort order.
        Positions are clipped to [0, 1] (a roll end point can lie past the arena
        edge).

        THE SORT KEY PUTS THE AIM POINT LAST, AND THAT IS NOT COSMETIC. Row ORDER is
        observable: it decides whose delay and hit count appear first. The key must
        still name every field a row is built from, so the aim cannot leave it -- but
        with the aim ranked early, two enemy spells alike in everything visible and
        different in where they were going came out in an order set by where they
        were going, and the fair observation changed when only the hidden aim
        changed. Measured: two states differing ONLY in two enemy aim points gave
        delay columns [0.03, 0.07] and [0.07, 0.03]. With the aim last, hidden data
        can only order rows whose every visible field is equal, and those rows write
        the same numbers, so their order cannot be seen.
    """

    BASE_FEATURES = 18
    SPELL_BASE_FEATURES = 14

    def __init__(
        self,
        max_entities: int = 96,
        reveal: Reveal | None = None,
        calibration: Calibration | None = None,
        max_spells: int = 16,
        unit_motion: bool = False,
        unit_stats: bool = False,
        unit_status: bool = False,
        unit_actions: bool = False,
        evolutions: bool = False,
        evolution_progress: bool = False,
        card_status: bool = False,
        button_index: bool = False,
        enemy_queue: bool = False,
        elixir_income: bool = False,
        own_button_pending: bool = False,
        own_waiting_plays: bool = False,
        enemy_card_cycle: bool = False,
        unit_buffs: bool = False,
        buff_names: Sequence[str] | None = None,
        unit_extras: bool = False,
    ) -> None:
        super().__init__(reveal, calibration)
        if buff_names is not None and not unit_buffs:
            raise ValueError(
                "buff_names pins the entity_buffs vocabulary, which only exists with "
                "unit_buffs=True"
            )
        self.max_entities = max_entities
        self.max_spells = max_spells
        # The shared vector's options, as SpatialObsBuilder takes them (they change only the
        # vector here; the spatial builder's evolutions flag adds planes too).
        self.evolutions = bool(evolutions)
        self.evolution_progress = bool(evolution_progress)
        self.card_status = bool(card_status)
        self.button_index = bool(button_index)
        self.enemy_queue = bool(enemy_queue)
        self.elixir_income = bool(elixir_income)
        self.own_button_pending = bool(own_button_pending)
        self.own_waiting_plays = bool(own_waiting_plays)
        self.enemy_card_cycle = bool(enemy_card_cycle)
        self.unit_motion = bool(unit_motion)
        self.unit_stats = bool(unit_stats)
        self.entity_status = bool(unit_status)
        self.entity_actions = bool(unit_actions)
        self.unit_buffs = bool(unit_buffs)
        self._pinned_buff_names = list(buff_names) if buff_names is not None else None
        self.unit_extras = bool(unit_extras)
        self._tracks = {t: UnitTrack() for t in TEAMS} if self.unit_motion else None
        self.entities_dropped: dict[int, int] = {t: 0 for t in TEAMS}
        self.spells_dropped: dict[int, int] = {t: 0 for t in TEAMS}
        self.buffs_dropped: dict[int, int] = {t: 0 for t in TEAMS}

    def _flags(self) -> dict[str, bool]:
        """Each appended-column flag and whether it is on, in ``ENTITY_EXTRA_COLUMNS`` order."""
        return {
            "unit_motion": self.unit_motion,
            "unit_stats": self.unit_stats,
            "unit_status": self.entity_status,
            "unit_actions": self.entity_actions,
            "unit_buffs": self.unit_buffs,
            "unit_extras": self.unit_extras,
        }

    def _bind_buffs(self, engine: Engine) -> dict[str, Any]:
        """The ``entity_buffs`` Box, after taking the vocabulary from the engine (or refusing)."""
        said = getattr(engine, "buff_kinds", None)
        kinds = said() if callable(said) else None
        if kinds is None:
            raise ValueError(
                f"unit_buffs needs each buff's kind, and {type(engine).__name__} does not say a "
                "buff vocabulary (RustEngine.buff_kinds(), royalesim 0.1.53 on). Use an engine "
                "that says it, or leave unit_buffs off."
            )
        self.buff_names, self._buff_ids = buff_vocabulary(kinds, self._pinned_buff_names)
        top = np.iinfo(np.uint8).max
        if len(self.buff_names) > top:
            raise ValueError(
                f"entity_buffs holds ids up to {top}, and the buff vocabulary has "
                f"{len(self.buff_names)} names"
            )
        return {
            "entity_buffs": spaces.Box(
                0, len(self.buff_names), shape=(self.max_entities, BUFF_SLOTS), dtype=np.uint8
            )
        }

    def bind(self, engine: Engine, action_parser: ActionParser) -> None:
        super().bind(engine, action_parser)
        buff_space = self._bind_buffs(engine) if self.unit_buffs else {}
        if self.unit_extras:
            ask = getattr(engine, "set_entity_extras", None)
            if not callable(ask):
                raise ValueError(
                    f"unit_extras reads the engine's extra unit values, and "
                    f"{type(engine).__name__} does not send them (RustEngine."
                    "set_entity_extras, royalesim 0.1.53 on). Use an engine that sends them, "
                    "or leave unit_extras off."
                )
            ask(True)
        self._extra = [
            column
            for flag, on in self._flags().items()
            if on
            for column in ENTITY_EXTRA_COLUMNS[flag]
        ]
        self._extra_at = self.BASE_FEATURES + self.num_cards + 1
        self.features = self._extra_at + len(self._extra)
        low = np.zeros(self.features, dtype=np.float32)
        high = np.ones(self.features, dtype=np.float32)
        for i, (_, lo, hi) in enumerate(self._extra):
            low[self._extra_at + i], high[self._extra_at + i] = lo, hi
        self._entity_low = np.tile(low, (self.max_entities, 1))
        self._entity_high = np.tile(high, (self.max_entities, 1))
        self.spell_features = self.SPELL_BASE_FEATURES + self.num_cards
        # Reveal.enemy_spell_aim APPENDS two columns rather than filling the two the
        # fair rows already have: a reveal must change the width (module doc), and
        # the fair aim columns mean "where MY spell is going", which is a different
        # feature from where the opponent's is.
        self._enemy_aim_at = self.spell_features if self.reveal.enemy_spell_aim else None
        if self._enemy_aim_at is not None:
            self.spell_features += 2
        self._space = spaces.Dict(
            {
                "entities": spaces.Box(self._entity_low, self._entity_high, dtype=np.float32),
                "spells": spaces.Box(
                    0.0, 1.0, shape=(self.max_spells, self.spell_features), dtype=np.float32
                ),
                "vector": spaces.Box(0.0, 1.0, shape=(self.vec_size,), dtype=np.float32),
                **buff_space,
                **self._mask_space_entries(),
            }
        )

    def channel_names(self) -> list[str]:
        """Entity columns, then spell columns; the card one-hots are the trailing run."""
        names = [
            *(f"entity.{n}" for n in ENTITY_FEATURE_NAMES),
            "entity.card_one_hot",
            *(f"entity.{n}" for n, _, _ in self._extra),
            *(f"spell.{n}" for n in SPELL_FEATURE_NAMES),
            "spell.card_one_hot",
        ]
        if self._enemy_aim_at is not None:
            names += ["spell.enemy_aim_x_own", "spell.enemy_aim_y_own"]
        return names

    def config(self) -> dict[str, Any]:
        out = {
            **super().config(),
            "max_entities": self.max_entities,
            "max_spells": self.max_spells,
        }
        for flag, on in self._flags().items():
            if on:
                out[flag] = True
        # The vocabulary bound to (the pin, else the engine's), so a checkpoint pins it. Before
        # bind an unpinned builder has none, and records none: [] would read as a pin to nothing.
        names = getattr(self, "buff_names", None)
        if names is None:
            names = self._pinned_buff_names
        if self.unit_buffs and names is not None:
            out["buff_names"] = list(names)
        for flag in ("evolutions", "evolution_progress", "card_status", "button_index",
                     "enemy_queue", "elixir_income"):
            if getattr(self, flag):
                out[flag] = True
        out.update(self._vector_config())
        return out

    def _extra_values(
        self, state: BattleState, team: int, by_uid: Mapping[int, EntityState]
    ) -> list[tuple[int, ...]]:
        """Each entity's appended-column inputs, as integers in list order (they join the sort
        key, so twins differing only in one of them still sort by what is seen)."""
        a = self.arena
        flags = self._flags()
        need_status = flags["unit_stats"] or flags["unit_status"] or flags["unit_actions"]
        if need_status:
            for e in state.entities:
                if status_of(e) is None or (flags["unit_actions"] and e.charge < 0):
                    asked = [f for f in ("unit_stats", "unit_status", "unit_actions") if flags[f]]
                    raise ValueError(
                        f"{', '.join(asked)} read what the engine says of each unit, and this "
                        f"engine says nothing (entity uid {e.uid}: status_flags {e.status_flags}, "
                        f"charge {e.charge}). Use an engine that reports them (royalesim 0.1.8 "
                        "on), or leave these flags off."
                    )
        track = None
        if self._tracks is not None:
            track = self._tracks[team]
            track.see(state, team, a)
        gap = track.tick - track.prev_tick if track is not None else 0
        out = []
        dropped = 0
        for e in state.entities:
            ox, oy = to_own(a, team, e.x, e.y)
            v: list[int] = []
            if flags["unit_motion"]:
                then = track.prev.get(e.uid) if track is not None and gap > 0 else None
                now = track.at.get(e.uid) if track is not None else None
                if then is None or now is None or track.prev_tick < 0:
                    v += [0, 0, 0]
                else:
                    den = gap * a.subtile
                    q = []
                    for axis in (0, 1):
                        num = (now[axis] - then[axis]) * VELOCITY_TICKS * 1000
                        m = min((2 * abs(num) + den) // (2 * den), VELOCITY_CLIP_MILLI)
                        q.append(m if num > 0 else -m)
                    v += [1, *q]
            if flags["unit_stats"]:
                target = by_uid.get(e.target_uid) if e.target_uid >= 0 else None
                if target is None:
                    v += [e.max_hp, e.shield, 0, 0, 0]
                else:
                    tx, ty = to_own(a, team, target.x, target.y)
                    v += [e.max_hp, e.shield, 1, tx - ox, ty - oy]
            if flags["unit_status"]:
                v += [int(e.status_flags)]
            if flags["unit_actions"]:
                fx, fy = (-e.facing[0], -e.facing[1]) if team == RED else e.facing
                if e.dest_x >= 0 and e.dest_y >= 0:
                    dx, dy = to_own(a, team, e.dest_x, e.dest_y)
                    dest = [1, dx - ox, dy - oy]
                else:
                    dest = [0, 0, 0]
                v += [e.charge, max(e.ability_ticks, 0), e.attack_phase, fx, fy, *dest]
            if flags["unit_buffs"]:
                slots = []
                for name, ms in e.buffs:
                    kind = self._buff_ids.get(name)
                    if kind is None:
                        raise ValueError(
                            f"entity uid {e.uid} carries buff {name!r}, which the engine's "
                            "buff_kinds() does not list, so it has no entity_buffs id"
                        )
                    slots.append((-ms, kind))
                slots.sort()
                dropped += max(0, len(slots) - BUFF_SLOTS)
                slots = slots[:BUFF_SLOTS] + [(0, 0)] * (BUFF_SLOTS - len(slots))
                v += [kind for _, kind in slots] + [-neg for neg, _ in slots]
            if flags["unit_extras"]:
                extra = [getattr(e, f) for f in UNIT_EXTRAS_FIELDS]
                if min(extra) < 0:
                    raise ValueError(
                        f"unit_extras reads the engine's extra unit values, and entity uid "
                        f"{e.uid} has none ({dict(zip(UNIT_EXTRAS_FIELDS, extra, strict=True))})"
                        ". The engine was not asked for them, or does not send them."
                    )
                if e.dash_state not in (0, 1, 2):
                    raise ValueError(
                        f"entity uid {e.uid} has dash_state {e.dash_state}, which the "
                        "unit_extras columns do not name (0 none, 1 standing, 2 dashing)"
                    )
                v += extra
            out.append(tuple(v))
        if flags["unit_buffs"]:
            self.buffs_dropped[team] = dropped
        return out

    def _write_extra(
        self, f: np.ndarray, v: tuple[int, ...], ids: np.ndarray | None = None
    ) -> None:
        """The appended columns of one row from ``_extra_values``'s integers, and its buff ids
        into ``ids`` (the row's ``entity_buffs`` slots)."""
        a = self.arena
        flags = self._flags()
        i, j = self._extra_at, 0
        if flags["unit_motion"]:
            f[i] = v[0]
            f[i + 1] = np.float32(v[1]) / np.float32(VELOCITY_CLIP_MILLI)
            f[i + 2] = np.float32(v[2]) / np.float32(VELOCITY_CLIP_MILLI)
            i, j = i + 3, j + 3
        if flags["unit_stats"]:
            max_hp, shield, has, tdx, tdy = v[j : j + 5]
            span = TARGET_OFFSET_TILES * a.subtile
            f[i] = min(1.0, math.log1p(max(max_hp, 0)) / 16.0)
            f[i + 1] = min(1.0, shield / HP_SCALE)
            f[i + 2] = has
            f[i + 3] = max(-1.0, min(1.0, tdx / span))
            f[i + 4] = max(-1.0, min(1.0, tdy / span))
            i, j = i + 5, j + 5
        if flags["unit_status"]:
            bits = v[j]
            for k in range(len(STATUS_BIT_NAMES)):
                f[i + k] = float(bits >> k & 1)
            i, j = i + len(STATUS_BIT_NAMES), j + 1
        if flags["unit_actions"]:
            charge, ticks, phase, fx, fy, has, ddx, ddy = v[j : j + 8]
            span = DEST_OFFSET_TILES * a.subtile
            f[i] = min(1.0, charge / 1000.0)
            f[i + 1] = min(1.0, ticks / ABILITY_TICKS_SCALE)
            if 0 <= phase <= 2:
                f[i + 2 + phase] = 1
            norm = math.hypot(fx, fy)
            if norm > 0:
                f[i + 5] = fx / norm
                f[i + 6] = fy / norm
            f[i + 7] = has
            f[i + 8] = max(-1.0, min(1.0, ddx / span))
            f[i + 9] = max(-1.0, min(1.0, ddy / span))
            i, j = i + 10, j + 8
        if flags["unit_buffs"]:
            if ids is not None:
                ids[:] = v[j : j + BUFF_SLOTS]
            for k, ms in enumerate(v[j + BUFF_SLOTS : j + 2 * BUFF_SLOTS]):
                f[i + k] = min(1.0, max(ms, 0) / BUFF_MS_SCALE)
            i, j = i + BUFF_SLOTS, j + 2 * BUFF_SLOTS
        if flags["unit_extras"]:
            spawn, wave, dash, dash_ticks, speed, hit_speed, jumping = v[j : j + 7]
            f[i] = min(1.0, spawn / SPAWN_MS_SCALE)
            f[i + 1] = min(1.0, wave / SPAWN_WAVE_SCALE)
            if dash:
                f[i + 1 + dash] = 1
            f[i + 4] = min(1.0, dash_ticks / DASH_TICKS_SCALE)
            f[i + 5] = max(-1.0, min(1.0, (speed - 100) / 100))
            f[i + 6] = max(-1.0, min(1.0, (hit_speed - 100) / 100))
            f[i + 7] = min(1, jumping)

    def observation_space(self) -> spaces.Dict:
        return self._space

    def build(self, state: BattleState, team: int, action_mask: np.ndarray) -> dict[str, Any]:
        a = self.arena
        rows = []
        extra = (
            self._extra_values(state, team, {e.uid: e for e in state.entities})
            if self._extra
            else [()] * len(state.entities)
        )
        for e, ev in zip(state.entities, extra, strict=True):
            ox, oy = to_own(a, team, e.x, e.y)
            enemy = int(e.team != team)
            card = self.num_cards if e.card_id == EMPTY_CARD else e.card_id
            rows.append(
                (
                    enemy,
                    oy,
                    ox,
                    int(e.kind),
                    card,
                    e.hp,
                    e.max_hp,
                    e.radius,
                    int(in_the_air(e, self.grounded_said)),
                    e.deploy_ticks,
                    e.stun_ticks,
                    e.knockback_ticks,
                    ev,
                    e,
                )
            )
        rows.sort(key=entity_row_key)
        self.entities_dropped[team] = max(0, len(rows) - self.max_entities)
        out = np.zeros((self.max_entities, self.features), dtype=np.float32)
        buff_ids = (
            np.zeros((self.max_entities, BUFF_SLOTS), dtype=np.uint8) if self.unit_buffs else None
        )
        for i, (enemy, oy, ox, kind, card, hp, *_, ev, e) in enumerate(rows[: self.max_entities]):
            f = out[i]
            f[0] = 1
            f[1 + enemy] = 1
            f[3 + kind] = 1
            f[7] = ox / a.width
            f[8] = oy / a.height
            f[9] = hp / max(1, e.max_hp)
            f[10] = min(1.0, hp / HP_SCALE)
            f[11] = e.radius / a.subtile
            f[12] = float(in_the_air(e, self.grounded_said))
            f[13] = float(e.deploy_ticks > 0)
            f[14] = min(1.0, e.deploy_ticks / 100.0)
            f[15] = float(e.stun_ticks > 0)
            f[16] = min(1.0, e.stun_ticks / 100.0)
            f[17] = float(e.knockback_ticks > 0)
            f[self.BASE_FEATURES + card] = 1
            if self._extra:
                self._write_extra(f, ev, None if buff_ids is None else buff_ids[i])
        np.clip(out, self._entity_low, self._entity_high, out=out)
        return {
            "entities": out,
            "spells": self._spell_rows(state, team),
            "vector": self._vector(state, team),
            **({} if buff_ids is None else {"entity_buffs": buff_ids}),
            **self._mask_entries(action_mask),
        }

    def _spell_rows(self, state: BattleState, team: int) -> np.ndarray:
        a = self.arena
        rows = []
        for sp in state.spells:
            if sp.motion not in MOTION_BIT:
                # Checked on EVERY row, before any is dropped past max_spells: a check on
                # the kept rows alone passes until the unknown one sorts into them.
                # Written as nothing, it would be a spell with no motion bit set, which a
                # network reads as a motion of its own that no test ever named.
                raise ValueError(
                    f"spell motion {sp.motion} (card {sp.card_id}) is not a protocol."
                    "SpellMotion. The engine added a motion; add it to SpellMotion and "
                    "to obs.MOTION_BIT, deciding which bit it sets."
                )
            ox, oy = to_own(a, team, sp.x, sp.y)
            ax, ay = to_own(a, team, sp.aim_x, sp.aim_y)
            rows.append(
                (
                    int(sp.team != team),
                    oy,
                    ox,
                    sp.motion,
                    sp.card_id,
                    sp.delay_ticks,
                    sp.travelled,
                    sp.length,
                    sp.hits,
                    ay,
                    ax,
                    sp,
                )
            )
        rows.sort(key=spell_row_key)
        self.spells_dropped[team] = max(0, len(rows) - self.max_spells)
        aim_at = self._enemy_aim_at
        out = np.zeros((self.max_spells, self.spell_features), dtype=np.float32)
        for i, (enemy, oy, ox, motion, card, delay, trav, length, hits, ay, ax, _) in enumerate(
            rows[: self.max_spells]
        ):
            f = out[i]
            f[0] = 1
            f[1 + enemy] = 1
            f[3 + MOTION_BIT[motion]] = 1
            f[7] = ox / a.width
            f[8] = oy / a.height
            if enemy:
                if aim_at is not None:
                    f[aim_at] = ax / a.width
                    f[aim_at + 1] = ay / a.height
            else:
                f[9] = ax / a.width
                f[10] = ay / a.height
            f[11] = min(1.0, delay / 100.0)
            f[12] = trav / length if length > 0 else 0.0
            f[13] = min(1.0, hits / 16.0)
            if 0 <= card < self.num_cards:
                f[self.SPELL_BASE_FEATURES + card] = 1
        np.clip(out, 0.0, 1.0, out=out)
        return out
