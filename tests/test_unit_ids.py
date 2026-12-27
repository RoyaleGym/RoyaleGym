"""``unit_ids``: which unit TYPE stands on each tile, beside ``card_ids``, which says which card
produced it (observation requirement row 22, owner 2026-10-05).

A summon carries its producer's card id: the Witch's skeletons read "Witch", Tombstone's read
"Tombstone", and a network that sees only ``card_ids`` learns one unit six times. The engine
says each entity's own type (``EntityState.unit_type``, an index into
``Engine.unit_types()``, royalesim 0.1.17 on). These tests use a MockEngine that says it the way
the engine does, so the planes are checked before and apart from any engine build: Goblins
dealt by the Goblins card and by the Goblin Barrel are one type under two producers.
"""

from __future__ import annotations

import json
import re

import msgspec
import numpy as np
import pytest

from royalegym.env import ClashParallelEnv
from royalegym.mock_engine import MockEngine
from royalegym.obs import (
    UNIT_ID_EMPTY,
    UNIT_ID_OFFSET,
    SpatialObsBuilder,
    unit_id_planes,
    unit_ids_digest,
)
from royalegym.protocol import BLUE, RED, EntityKind, ShuffleMode
from royalegym.replay import ReplayRecorder
from royalegym.rust_engine import CORE_IMPORT_ERROR, core_available
from royalegym.state_mutator import DefaultStateMutator

DECK = ["Goblins", "GoblinBarrel", "Knight", "Archer", "Giant", "Minions", "Fireball", "Zap"]
#: The unit each card puts down; two producers of one type, as the engine's data has them.
UNIT_OF = {"Goblins": "Goblin", "GoblinBarrel": "Goblin", "Knight": "Knight",
           "Archer": "Archer", "Giant": "Giant", "Minions": "Minion"}
UNITS = sorted({*UNIT_OF.values(), "KingTower", "PrincessTower", "Musketeer", "Valkyrie"})


class UnitTypedMock(MockEngine):
    """MockEngine that says each entity's unit type, in the engine's layout."""

    def unit_types(self) -> list[str]:
        return list(UNITS)

    def state(self):
        s = super().state()
        names = {c.card_id: c.name for c in self.cards()}

        def typed(e):
            if e.kind == EntityKind.KING_TOWER:
                unit = "KingTower"
            elif e.kind == EntityKind.PRINCESS_TOWER:
                unit = "PrincessTower"
            else:
                unit = UNIT_OF[names[e.card_id]]
            return msgspec.structs.replace(e, unit_type=UNITS.index(unit))

        return msgspec.structs.replace(s, entities=[typed(e) for e in s.entities])


def _env(engine=None, **builder) -> ClashParallelEnv:
    eng = engine or UnitTypedMock()
    ids = {c.name: c.card_id for c in eng.cards()}
    deck = [ids[n] for n in DECK]
    return ClashParallelEnv(
        eng, obs_builder=SpatialObsBuilder(card_identity=True, unit_identity=True, **builder),
        # Unshuffled: the opening hand is the deck's first four, Goblins and the Barrel among them.
        state_mutator=DefaultStateMutator(decks=[deck, deck], shuffle=ShuffleMode.NONE),
    )


def _play(env, name: str, x_tile: int, y_tile: int) -> None:
    """Blue plays ``name`` on its own half, at a tile in its own frame."""
    hand = env.battle_state.players[BLUE].hand
    ids = {c.name: c.card_id for c in env.engine.cards()}
    slot = hand.index(ids[name])
    parser = env.action_parser
    action = 1 + slot * parser.nx * parser.ny + y_tile * parser.nx + x_tile
    assert env.action_masks("blue")[action], f"{name} cannot go at ({x_tile}, {y_tile})"
    env.step({"blue": action, "red": 0})


def test_one_unit_type_under_two_producers() -> None:
    """Goblins from the Goblins card and from a Goblin Barrel: card_ids names two producers,
    unit_ids names one type."""
    env = _env()
    env.reset(seed=3)
    while env.battle_state.tick < env.engine.rules().deploy_lockout_ticks:
        env.step({"blue": 0, "red": 0})
    ids = {c.name: c.card_id for c in env.engine.cards()}
    seen: dict[int, set[int]] = {}
    for _ in range(80):
        hand = env.battle_state.players[BLUE].hand
        for name, x in (("Goblins", 3), ("GoblinBarrel", 14)):
            if ids[name] in hand and env.battle_state.players[BLUE].elixir_milli >= 3000:
                _play(env, name, x, 10)
        env.step({"blue": 0, "red": 0})
        obs = env._obs["blue"]
        for card in ("Goblins", "GoblinBarrel"):
            where = obs["card_ids"][0] == 2 + ids[card]
            if where.any():
                seen.setdefault(ids[card], set()).update(obs["unit_ids"][0][where].tolist())
        if len(seen) == 2:
            break
    goblin = UNIT_ID_OFFSET + UNITS.index("Goblin")
    assert seen == {ids["Goblins"]: {goblin}, ids["GoblinBarrel"]: {goblin}}, seen


def test_each_tile_shows_the_entity_card_ids_shows() -> None:
    """Two entities on one tile: both planes keep the lowest uid, so unit_ids and card_ids
    describe the same unit cell for cell, on both seats' frames."""
    env = _env()
    env.reset(seed=1)
    state = env.battle_state
    arena = env.engine.arena()
    towers = [e for e in state.entities if e.kind == EntityKind.PRINCESS_TOWER]
    a, b = towers[0], towers[1]
    knight = msgspec.structs.replace(a, uid=10_000, kind=EntityKind.TROOP, card_id=0,
                                     tower_slot=-1, unit_type=UNITS.index("Knight"))
    first = msgspec.structs.replace(b, uid=1, x=a.x, y=a.y, team=a.team)
    entities = [knight, first, *state.entities]
    for team in (BLUE, RED):
        units = unit_id_planes(entities, team, arena, len(UNITS))
        from royalegym.obs import card_id_planes

        cards = card_id_planes(entities, team, arena, len(env.engine.cards()))
        same = (units == UNIT_ID_EMPTY) == (cards == 0)
        assert same.all(), "the two planes cover the same tiles"
    own = unit_id_planes(entities, a.team, arena, len(UNITS))
    assert UNIT_ID_OFFSET + UNITS.index("Knight") not in own, "the higher uid lost the tile"


def test_the_key_its_space_and_the_config() -> None:
    env = _env()
    obs, _ = env.reset(seed=2)
    space = env.observation_space("blue")["unit_ids"]
    assert space.dtype == np.uint8
    assert space.shape == (2, env.engine.arena().tiles_y, env.engine.arena().tiles_x)
    assert int(space.high.max()) + 1 == len(UNITS) + UNIT_ID_OFFSET
    assert space.contains(obs["blue"]["unit_ids"])
    tower = UNIT_ID_OFFSET + UNITS.index("PrincessTower")
    assert (obs["blue"]["unit_ids"][0] == tower).any()
    assert (obs["blue"]["unit_ids"][1] == tower).any()
    config = env.obs_builder.config()
    assert config["unit_identity"] is True
    assert config["unit_names"] == UNITS


def test_off_by_default_and_nothing_moves() -> None:
    """Without the switch: no key, and config() has none of its fields, so an existing config
    and its hash are what they were."""
    plain = SpatialObsBuilder(card_identity=True)
    env = ClashParallelEnv(UnitTypedMock(), obs_builder=plain)
    obs, _ = env.reset(seed=1)
    assert "unit_ids" not in obs["blue"]
    assert "unit_ids" not in env.observation_space("blue").spaces
    assert not {"unit_identity", "unit_names"} & set(plain.config())


def test_a_pinned_vocabulary_refuses_another() -> None:
    other = [*UNITS[:3], "Zzz", *UNITS[4:]]
    with pytest.raises(ValueError, match="unit_ids"):
        _env(unit_names=other)
    # The same names bind.
    _env(unit_names=list(UNITS))
    with pytest.raises(ValueError, match="unit_identity"):
        SpatialObsBuilder(unit_names=UNITS)


def test_an_engine_that_does_not_say_the_type_is_refused() -> None:
    """No vocabulary (MockEngine as it ships, an engine before royalesim 0.1.17): refused at
    bind. A vocabulary but an entity whose type is not said: refused at the first build, rather
    than drawn as a type."""
    with pytest.raises(ValueError, match="unit type"):
        _env(engine=MockEngine())

    class Unsaid(UnitTypedMock):
        def state(self):
            s = MockEngine.state(self)
            return s  # every unit_type left at -1

    env = _env(engine=Unsaid())
    with pytest.raises(ValueError, match="unit_type"):
        env.reset(seed=1)


def test_the_trace_header_carries_the_vocabulary() -> None:
    rec = ReplayRecorder()
    env = _env()
    env.recorder = rec
    env.reset(seed=1)
    env.step({"blue": 0, "red": 0})
    assert rec.trace.header.unit_types == UNITS
    plain = ReplayRecorder()
    env = ClashParallelEnv(MockEngine(), recorder=plain)
    env.reset(seed=1)
    assert plain.trace.header.unit_types == []


def test_unit_type_is_the_engines_last_entity_column_and_not_said_by_default() -> None:
    """``unit_type`` trails ``ability_ticks`` and ends the engine's own row; a row from an engine
    before it decodes as -1. Only the opt-in extra values (``ENTITY_EXTRA_FIELDS``) follow it."""
    from royalegym.protocol import ENTITY_EXTRA_FIELDS, EntityState

    fields = EntityState.__struct_fields__
    at = fields.index("unit_type")
    assert fields[at - 1 : at + 1] == ("ability_ticks", "unit_type")
    assert fields[at + 1 :] == ENTITY_EXTRA_FIELDS
    eng = MockEngine()
    eng.reset(1, DefaultStateMutator().build(np.random.default_rng(0), eng.cards()))
    row = msgspec.to_builtins(eng.state().entities[0])
    assert len(row) == len(fields)
    old = msgspec.convert(row[:at], EntityState)
    assert old.unit_type == -1
    new = msgspec.convert([*row[:at], 17], EntityState)
    assert new.unit_type == 17


class SplitBarrelMock(UnitTypedMock):
    """The Barrel's goblins on a row of their own, as the game's data gives some summons."""

    def unit_types(self) -> list[str]:
        return sorted([*UNITS, "BarrelGoblin"])

    def state(self):
        s = MockEngine.state(self)
        names = {c.card_id: c.name for c in self.cards()}
        vocab = self.unit_types()

        def typed(e):
            if e.kind == EntityKind.KING_TOWER:
                unit = "KingTower"
            elif e.kind == EntityKind.PRINCESS_TOWER:
                unit = "PrincessTower"
            elif names[e.card_id] == "GoblinBarrel":
                unit = "BarrelGoblin"
            else:
                unit = UNIT_OF[names[e.card_id]]
            return msgspec.structs.replace(e, unit_type=vocab.index(unit))

        return msgspec.structs.replace(s, entities=[typed(e) for e in s.entities])


def _goblin_values(env) -> dict[str, set[int]]:
    """unit_ids values under Blue's Goblins and Goblin Barrel goblins, after both are played."""
    env.reset(seed=3)
    while env.battle_state.tick < env.engine.rules().deploy_lockout_ticks:
        env.step({"blue": 0, "red": 0})
    ids = {c.name: c.card_id for c in env.engine.cards()}
    seen: dict[str, set[int]] = {}
    for _ in range(80):
        hand = env.battle_state.players[BLUE].hand
        for name, x in (("Goblins", 3), ("GoblinBarrel", 14)):
            if ids[name] in hand and env.battle_state.players[BLUE].elixir_milli >= 3000:
                _play(env, name, x, 10)
        env.step({"blue": 0, "red": 0})
        obs = env._obs["blue"]
        for card in ("Goblins", "GoblinBarrel"):
            where = obs["card_ids"][0] == 2 + ids[card]
            if where.any():
                seen.setdefault(card, set()).update(obs["unit_ids"][0][where].tolist())
        if len(seen) == 2:
            return seen
    return seen


def test_an_alias_writes_a_row_as_its_base_type() -> None:
    """Without aliases the Barrel's own row is its own type; with the alias it is a Goblin, and
    the vocabulary drops the aliased name."""
    apart = _goblin_values(_env(engine=SplitBarrelMock()))
    assert apart["Goblins"] != apart["GoblinBarrel"], apart
    env = _env(engine=SplitBarrelMock(), unit_aliases={"BarrelGoblin": "Goblin"})
    merged = _goblin_values(env)
    assert merged["Goblins"] == merged["GoblinBarrel"], merged
    builder = env.obs_builder
    assert builder.unit_vocabulary == UNITS
    assert int(env.observation_space("blue")["unit_ids"].high.max()) + 1 == (
        len(UNITS) + UNIT_ID_OFFSET
    )
    assert builder.config()["unit_aliases"] == {"BarrelGoblin": "Goblin"}
    assert builder.config()["unit_names"] == sorted([*UNITS, "BarrelGoblin"])


def test_the_digest_names_the_effective_vocabulary() -> None:
    plain = _env(engine=SplitBarrelMock()).obs_builder.unit_ids_digest
    merged = _env(engine=SplitBarrelMock(), unit_aliases={"BarrelGoblin": "Goblin"})
    again = _env(engine=SplitBarrelMock(), unit_aliases={"BarrelGoblin": "Goblin"})
    assert merged.obs_builder.unit_ids_digest == again.obs_builder.unit_ids_digest
    assert merged.obs_builder.unit_ids_digest != plain
    assert len(plain) == 16


def test_a_bad_alias_map_is_refused() -> None:
    for aliases, word in (
        ({"Nobody": "Goblin"}, "Nobody"),
        ({"BarrelGoblin": "Nobody"}, "Nobody"),
        ({"BarrelGoblin": "Goblin", "Goblin": "Knight"}, "chain"),
        ({"Goblin": "Goblin"}, "itself"),
    ):
        with pytest.raises(ValueError, match=word):
            _env(engine=SplitBarrelMock(), unit_aliases=aliases)
    with pytest.raises(ValueError, match="unit_identity"):
        SpatialObsBuilder(unit_aliases={"BarrelGoblin": "Goblin"})


def _engine_card_table(arm: str | None = None) -> dict:
    """The card table ``arm`` (the ledger's when None) as the engine reads it."""
    from royalegym.rust_engine import engine_card_table

    path, text = engine_card_table(arm)
    return json.loads(text if text is not None else path.read_text(encoding="utf-8"))


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_every_shipped_alias_pair_differs_only_on_its_declared_fields() -> None:
    """SAME_UNIT_ALIASES merges rows that are one unit to a player. In each card table the
    engine plays a battle on (``protocol.CARD_TABLES``, those it has a copy of: the 15.535 one,
    the 16.635 one, the default from royalesim 0.1.65, the 17.456 one from 0.1.65, and its
    Season 90 one from 0.1.68), each pair
    has identical stats except the fields SAME_UNIT_ALIAS_DIFFERENCES declares for it (a timing
    no player can read off the unit), and each declared field differs on at least one of them. A
    data build that splits a pair on anything else fails here, rather than the planes quietly
    mixing two units under one id. So does a declared difference that is gone from every table,
    which would leave the declaration out of date, and an engine without a copy of a table its
    release plays (``_tables_played``). Bookkeeping fields (the row's own name, where its numbers
    came from) are not stats."""
    from royalegym.obs import SAME_UNIT_ALIAS_DIFFERENCES, SAME_UNIT_ALIASES
    from royalegym.protocol import CARD_TABLES
    from royalegym.rust_engine import engine_card_table

    assert set(SAME_UNIT_ALIAS_DIFFERENCES) <= set(SAME_UNIT_ALIASES), "a difference no alias has"
    bookkeeping = {"name", "damage_source", "overlays", "raw", "source_table"}
    seen: dict[str, set[str]] = {alias: set() for alias in SAME_UNIT_ALIASES}
    read = []
    for arm in CARD_TABLES:
        if engine_card_table(arm) == (None, None):
            continue  # this engine has no copy of the table, and refuses its arm
        read.append(arm)
        table = _engine_card_table(arm)
        units = table["units"]
        missing = sorted({n for pair in SAME_UNIT_ALIASES.items() for n in pair} - set(units))
        assert not missing, f"{arm} has no rows {missing[:4]}"
        for alias, base in SAME_UNIT_ALIASES.items():
            a = {k: v for k, v in units[alias].items() if k not in bookkeeping}
            b = {k: v for k, v in units[base].items() if k not in bookkeeping}
            differ = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
            declared = set(SAME_UNIT_ALIAS_DIFFERENCES.get(alias, ()))
            assert differ <= declared, f"{arm}: {alias} -> {base}: the rows differ on {differ}"
            seen[alias] |= differ
    assert _tables_played() <= set(read), read
    stale = {a: sorted(set(d) - seen[a]) for a, d in SAME_UNIT_ALIAS_DIFFERENCES.items()
             if set(d) - seen[a]}
    assert not stale, f"declared differences no table has: {stale}"


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_no_shipped_alias_pair_is_split_by_a_calibration_value() -> None:
    """The card table is not all the engine plays: a calibration value table (a section's entry
    whose value maps row names to field values, such as cards.CLIENT16402_VALUES) replaces
    fields of the rows it NAMES when the battle loads. Two rows with identical table entries
    then play differently when only one is named (the evolved Goblin Cage's brawler had 1080 hp
    at level 11, the plain one 1121). Each alias and its base must be named the same way in
    every such table the engine was built with."""
    from royalegym.obs import SAME_UNIT_ALIASES
    from royalegym.rust_engine import RustEngine, client_overrides

    raw = RustEngine().calibration.raw
    tables = {}
    for section, entries in raw.items():
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            value = entry.get("value") if isinstance(entry, dict) else None
            values = value.get("values") if isinstance(value, dict) else None
            if isinstance(values, dict):
                tables[f"{section}.{key}"] = values
    assert "cards.CLIENT16402_VALUES" in tables, sorted(tables)
    # A client's own arms (the 17.456 tables', ``TABLE_CLIENT``) run beside the ledger, and an
    # engine's .calibration keeps only the keys the mask follows: read their value tables here.
    # Neither client's arms carry one today; any arm that is not a value table must be named in
    # CLIENT_ARMS_WITHOUT_VALUES, so a new one is looked at rather than passed over.
    for client in sorted({c for t, c in TABLE_CLIENT.items() if _plays(t)}):
        for key, value in client_overrides(client).items():
            values = value.get("values") if isinstance(value, dict) else None
            if isinstance(values, dict):
                tables[f"client_overrides({client!r}) {key}"] = values
            else:
                assert key in CLIENT_ARMS_WITHOUT_VALUES, (client, key, value)
    for name, values in tables.items():
        for alias, base in SAME_UNIT_ALIASES.items():
            assert values.get(alias) == values.get(base), (
                f"{name} sets {alias} to {values.get(alias)} and {base} to "
                f"{values.get(base)}: the engine plays the pair differently"
            )


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_goblins_from_both_goblin_cards_and_the_three_musketeers_read_one_type_aliased() -> None:
    """On RustEngine's 15.535 table: the Goblins card's goblins (row Goblin_Stab) and the Goblin
    Barrel's (Goblin) are two rows in raw ``unit_ids`` and one, Goblin, under SAME_UNIT_ALIASES;
    the Three Musketeers' three rows become one. Train's ruling, 2026-10-06: what a player sees,
    and card_ids still names each goblin's card. On the 16.635 table, the default since
    royalesim 0.1.65, the Goblin Barrel's goblins are a row of their own, BarrelGoblin, which
    no shipped alias merges: they read as their own type there."""
    from royalegym.obs import SAME_UNIT_ALIASES, unit_vocabulary
    from royalegym.protocol import DeployCommand, DeployStatus, MatchSetup
    from royalegym.rust_engine import RustEngine
    from royalegym.state_mutator import deck_ids

    def types_by_card(
        names: list[str], plays: list[tuple[int, int]], table: str = "client15535"
    ) -> dict[str, set[str]]:
        eng = RustEngine(calibration_overrides={"cards.CARD_TABLE": table})
        deck = deck_ids(names, eng.cards())
        eng.reset(1, MatchSetup(decks=[deck, deck], shuffle=0, elixir_milli=[10000, 10000],
                                start_tick=eng.rules().deploy_lockout_ticks))
        t = eng.arena().subtile
        for slot, x_tile in plays:
            cmd = DeployCommand(BLUE, slot, x_tile * t + t // 2, 8 * t + t // 2)
            assert eng.step([cmd], 1)[0].status == DeployStatus.OK, names[slot]
        unit_names = eng.unit_types()
        card_names = {c.card_id: c.name for c in eng.cards()}
        seen: dict[str, set[str]] = {}
        for _ in range(100):  # the barrel lands and opens within two seconds or so
            eng.step([], 1)
            for e in eng.state().entities:
                if e.team == BLUE and e.kind == EntityKind.TROOP:
                    seen.setdefault(card_names[e.card_id], set()).add(unit_names[e.unit_type])
        return seen

    def aliased(rows: set[str], table: str = "client15535") -> set[str]:
        names = RustEngine(calibration_overrides={"cards.CARD_TABLE": table}).unit_types()
        vocab, lookup = unit_vocabulary(names, SAME_UNIT_ALIASES)
        return {vocab[lookup[names.index(r)]] for r in rows}

    rest = ["Knight", "Archer", "Giant", "Minions", "Fireball", "Zap"]
    goblins = types_by_card(["Goblins", "GoblinBarrel", *rest], [(0, 4), (1, 13)])
    assert goblins == {"Goblins": {"Goblin_Stab"}, "GoblinBarrel": {"Goblin"}}, goblins
    assert aliased(goblins["Goblins"]) == aliased(goblins["GoblinBarrel"]) == {"Goblin"}
    table = "client160635007_20261103"
    on_16635 = types_by_card(["Goblins", "GoblinBarrel", *rest], [(0, 4), (1, 13)], table)
    assert on_16635 == {"Goblins": {"Goblin_Stab"}, "GoblinBarrel": {"BarrelGoblin"}}, on_16635
    assert aliased(on_16635["Goblins"], table) == {"Goblin"}
    assert aliased(on_16635["GoblinBarrel"], table) == {"BarrelGoblin"}
    musketeers = types_by_card(["ThreeMusketeers", *rest, "Musketeer"], [(0, 9)])
    rework = {f"ThreeMusketeer_Rework_Character_{i}" for i in (1, 2, 3)}
    assert musketeers == {"ThreeMusketeers": rework}, musketeers
    assert aliased(musketeers["ThreeMusketeers"]) == {"ThreeMusketeer_Rework_Character_1"}


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_the_engine_names_each_unit_by_its_own_type() -> None:
    """On RustEngine (royalesim 0.1.17 on): the Witch's skeletons and the Skeletons card's give
    one unit type with two producers, and the towers give their own rows. The vocabulary is
    sorted, and every entity's type lies inside it."""
    from royalegym.protocol import DeployCommand, DeployStatus, MatchSetup
    from royalegym.rust_engine import RustEngine
    from royalegym.state_mutator import deck_ids

    eng = RustEngine()
    names = eng.unit_types()
    assert names == sorted(names)
    assert {"Skeleton", "KingTower", "PrincessTower"} <= set(names)
    deck = deck_ids(["Witch", "Skeletons", "Knight", "Archer", "Giant", "Minions", "Fireball",
                     "Zap"], eng.cards())
    eng.reset(1, MatchSetup(decks=[deck, deck], shuffle=0, elixir_milli=[10000, 10000],
                            start_tick=eng.rules().deploy_lockout_ticks))
    arena = eng.arena()
    t = arena.subtile
    for slot, x_tile in ((0, 4), (1, 13)):  # the Witch, then the Skeletons
        cmd = DeployCommand(BLUE, slot, x_tile * t + t // 2, 8 * t + t // 2)
        assert eng.step([cmd], 1)[0].status == DeployStatus.OK
    ids = {c.name: c.card_id for c in eng.cards()}
    producers: dict[str, set[int]] = {}
    for _ in range(400):  # the Witch summons her first skeletons a few seconds in
        eng.step([], 5)
        for e in eng.state().entities:
            assert 0 <= e.unit_type < len(names), e
            producers.setdefault(names[e.unit_type], set()).add(e.card_id)
        if {ids["Witch"], ids["Skeletons"]} <= producers.get("Skeleton", set()):
            break
    assert {ids["Witch"], ids["Skeletons"]} <= producers["Skeleton"], producers
    kinds = {names[e.unit_type] for e in eng.state().entities if e.kind in (
        EntityKind.KING_TOWER, EntityKind.PRINCESS_TOWER)}
    assert kinds == {"KingTower", "PrincessTower"}
    builder = SpatialObsBuilder(card_identity=True, unit_identity=True)
    env = ClashParallelEnv(eng, obs_builder=builder,
                           state_mutator=DefaultStateMutator(decks=[deck, deck]))
    obs, _ = env.reset(seed=1)
    assert env.observation_space("blue")["unit_ids"].contains(obs["blue"]["unit_ids"])
    assert builder.config()["unit_names"] == names


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_the_graveyards_skeletons_are_skeletons_only_through_the_alias_map() -> None:
    """On RustEngine: a cast Graveyard's skeletons read their own data row in raw ``unit_ids``
    and Skeleton with ``unit_aliases=SAME_UNIT_ALIASES`` (Train's ruling: the same unit to a
    player)."""
    from royalegym.obs import SAME_UNIT_ALIASES
    from royalegym.protocol import ShuffleMode
    from royalegym.rust_engine import RustEngine
    from royalegym.state_mutator import deck_ids

    if "Graveyard_rework_Skeleton" not in (RustEngine().unit_types() or []):
        pytest.skip("SKIPPED, NOT PASSED: this card table has no Graveyard_rework_Skeleton row")
    names = ["Graveyard", "Knight", "Archer", "Giant", "Minions", "Fireball", "Zap", "Musketeer"]
    read = {}
    for label, aliases in (("raw", None), ("aliased", SAME_UNIT_ALIASES)):
        eng = RustEngine()
        deck = deck_ids(names, eng.cards())
        builder = SpatialObsBuilder(card_identity=True, unit_identity=True, unit_aliases=aliases)
        env = ClashParallelEnv(eng, obs_builder=builder, state_mutator=DefaultStateMutator(
            decks=[deck, deck], shuffle=ShuffleMode.NONE))
        env.reset(seed=1)
        while env.battle_state.tick < eng.rules().deploy_lockout_ticks + 200:
            env.step({"blue": 0, "red": 0})
        parser = env.action_parser
        cast = 1 + 26 * parser.nx + 9  # hand slot 0 (the Graveyard), enemy half, own frame
        assert env.action_masks("blue")[cast]
        env.step({"blue": cast, "red": 0})
        graveyard = {c.name: c.card_id for c in eng.cards()}["Graveyard"]
        seen: set[int] = set()
        for _ in range(40):
            env.step({"blue": 0, "red": 0})
            obs = env._obs["blue"]
            seen |= set(obs["unit_ids"][0][obs["card_ids"][0] == 2 + graveyard].tolist())
        read[label] = sorted(builder.unit_vocabulary[v - UNIT_ID_OFFSET] for v in seen)
    assert read == {"raw": ["Graveyard_rework_Skeleton"], "aliased": ["Skeleton"]}, read


# --- A pinned vocabulary may hold more than the engine says (Train 10-09) -------------------------
#
# Training mixes battles replayed on two card tables, and a newer table inserts unit types, which
# shifts every later engine index. A pin that holds both tables' names (any order; append-only is
# the stable choice) numbers every unit by its place in the PIN, so both tables give one
# vocabulary and one digest. Only an engine type the pin lacks is refused.

#: The old vocabulary with the newer table's type appended, plus one neither engine says.
PIN = [*UNITS, "BarrelGoblin", "Unsaid"]


def _random_obs(env, seed: int, steps: int = 60) -> list[dict]:
    """Both seats' observations over a seeded random battle, moves read off the masks."""
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = [obs]
    for _ in range(steps):
        if not env.agents:
            break
        acts = {}
        for agent in env.agents:
            legal = np.flatnonzero(obs[agent]["action_mask"])
            legal = legal[legal != 0]
            acts[agent] = int(rng.choice(legal)) if len(legal) and rng.random() < 0.5 else 0
        obs, *_ = env.step(acts)
        out.append(obs)
    return out


@pytest.mark.parametrize("engine", [UnitTypedMock, SplitBarrelMock])
def test_a_superset_pin_numbers_every_unit_by_its_place_in_the_pin(engine) -> None:
    said = engine().unit_types()
    pinned = _random_obs(_env(engine=engine(), unit_names=PIN), 5)
    plain = _random_obs(_env(engine=engine()), 5)
    assert len(pinned) == len(plain) > 30
    shown = 0
    for p, q in zip(pinned, plain, strict=True):
        for agent in ("blue", "red"):
            for key, want in q[agent].items():
                got = p[agent][key]
                if key != "unit_ids":
                    assert got.tobytes() == want.tobytes(), key
                    continue
                # The same tiles, each unit renamed from its engine index to its pin index.
                expect = np.where(
                    want == UNIT_ID_EMPTY,
                    UNIT_ID_EMPTY,
                    np.vectorize(lambda v: UNIT_ID_OFFSET + PIN.index(said[v - UNIT_ID_OFFSET]))(
                        np.maximum(want, UNIT_ID_OFFSET)
                    ),
                ).astype(np.uint8)
                assert got.tobytes() == expect.tobytes()
                shown += int((got != UNIT_ID_EMPTY).sum())
    assert shown > 100  # vacuity: many units were drawn
    env = _env(engine=engine(), unit_names=PIN)
    env.reset(seed=1)
    assert int(env.observation_space("blue")["unit_ids"].high.max()) + 1 == (
        len(PIN) + UNIT_ID_OFFSET
    )
    assert env.obs_builder.config()["unit_names"] == PIN


def test_both_vocabularies_under_one_pin_give_one_digest_and_one_id_per_unit() -> None:
    """The newer table's insertion shifts the engine's indices; under the pin a Goblin is the
    same id on both, the Barrel's own row has its own, and the digests agree."""
    old = _env(engine=UnitTypedMock(), unit_names=PIN)
    new = _env(engine=SplitBarrelMock(), unit_names=PIN)
    old_values, new_values = _goblin_values(old), _goblin_values(new)
    goblin = UNIT_ID_OFFSET + PIN.index("Goblin")
    assert old_values == {"Goblins": {goblin}, "GoblinBarrel": {goblin}}, old_values
    assert new_values == {
        "Goblins": {goblin},
        "GoblinBarrel": {UNIT_ID_OFFSET + PIN.index("BarrelGoblin")},
    }, new_values
    assert old.obs_builder.unit_ids_digest == new.obs_builder.unit_ids_digest
    assert old.obs_builder.unit_ids_digest == unit_ids_digest(PIN, None)
    # Without the pin the two engines number units differently: the case the pin exists for.
    assert _env(engine=UnitTypedMock()).obs_builder.unit_ids_digest != (
        _env(engine=SplitBarrelMock()).obs_builder.unit_ids_digest
    )


def test_aliases_under_a_superset_pin_may_name_a_unit_one_engine_lacks() -> None:
    aliases = {"BarrelGoblin": "Goblin"}
    old = _env(engine=UnitTypedMock(), unit_names=PIN, unit_aliases=aliases)
    new = _env(engine=SplitBarrelMock(), unit_names=PIN, unit_aliases=aliases)
    goblin = UNIT_ID_OFFSET + [n for n in PIN if n not in aliases].index("Goblin")
    assert _goblin_values(new) == {"Goblins": {goblin}, "GoblinBarrel": {goblin}}
    assert _goblin_values(old) == {"Goblins": {goblin}, "GoblinBarrel": {goblin}}
    assert old.obs_builder.unit_ids_digest == new.obs_builder.unit_ids_digest
    assert old.obs_builder.unit_vocabulary == [n for n in PIN if n not in aliases]


def test_a_pin_equal_to_the_engine_s_list_changes_nothing() -> None:
    for engine, aliases in ((UnitTypedMock, None), (SplitBarrelMock, {"BarrelGoblin": "Goblin"})):
        said = engine().unit_types()
        pinned = _random_obs(_env(engine=engine(), unit_names=said, unit_aliases=aliases), 6)
        plain = _random_obs(_env(engine=engine(), unit_aliases=aliases), 6)
        for p, q in zip(pinned, plain, strict=True):
            for agent in ("blue", "red"):
                for key in q[agent]:
                    assert p[agent][key].tobytes() == q[agent][key].tobytes(), key


def test_a_pin_that_lacks_a_unit_the_engine_says_or_repeats_one_is_refused() -> None:
    with pytest.raises(ValueError, match="BarrelGoblin"):
        _env(engine=SplitBarrelMock(), unit_names=list(UNITS))
    with pytest.raises(ValueError, match="Knight"):
        _env(unit_names=[n for n in PIN if n != "Knight"])
    with pytest.raises(ValueError, match="twice"):
        _env(unit_names=[*PIN, "Goblin"])
    with pytest.raises(ValueError, match="Nobody"):
        _env(unit_names=PIN, unit_aliases={"Nobody": "Goblin"})


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_on_rustengine_a_reordered_superset_pin_renumbers_every_unit_by_name() -> None:
    """The real engine's vocabulary, pinned reversed with a name it does not say: the same
    tiles, each unit at its pinned place, every other key unchanged, with the shipped aliases."""
    from royalegym.obs import SAME_UNIT_ALIASES
    from royalegym.rust_engine import RustEngine

    said = RustEngine().unit_types()
    pin = ["NotSaidByThisTable", *reversed(said)]
    aliases = dict(SAME_UNIT_ALIASES)

    def run(**builder):
        return _random_obs(ClashParallelEnv(RustEngine(), obs_builder=SpatialObsBuilder(
            card_identity=True, unit_identity=True, unit_aliases=aliases, **builder)), 9, 120)

    plain, pinned = run(), run(unit_names=pin)
    plain_vocab = [n for n in said if n not in aliases]
    pin_vocab = [n for n in pin if n not in aliases]
    to_pin = np.zeros(256, dtype=np.uint8)
    for i, name in enumerate(plain_vocab):
        to_pin[UNIT_ID_OFFSET + i] = UNIT_ID_OFFSET + pin_vocab.index(name)
    shown = 0
    for p, q in zip(pinned, plain, strict=True):
        for agent in ("blue", "red"):
            for key, want in q[agent].items():
                got = p[agent][key]
                if key == "unit_ids":
                    assert got.tobytes() == to_pin[want].tobytes()
                    shown += int((got != UNIT_ID_EMPTY).sum())
                else:
                    assert got.tobytes() == want.tobytes(), key
    assert shown > 500


def _royalesim_version() -> tuple[int, ...]:
    import royalesim

    return tuple(int(part) for part in royalesim.__version__.split(".")[:3])


#: The unit types a client card table says beyond the 15.535 table's (client15535, the default until
#: royalesim 0.1.65), in the engine's order (CHANGELOG.md names them): the 16.635 table (royalesim
#: 0.1.43, the default since 0.1.65), which says the Evo Giant's own type since royalesim 0.1.44,
#: the 17.456 table (royalesim 0.1.65, ``client_overrides("17.456")``), which adds the
#: Barbarian King, and its Season 90 table (royalesim 0.1.68,
#: ``client_overrides("17.456-20261207")``), which adds the Evo Archer Queen's two types too.
TABLE_EXTRA_UNITS = {
    "client160635007_20261103": [
        "BarrelGoblin", "ElectroGiant_EV1", "Giant_EV1", "IceWizardHero", "IceWizardHero_IceCube",
    ],
    "client172612006": [
        "BarbarianKing", "BarrelGoblin", "ElectroGiant_EV1", "ElectroWizardHero", "Giant_EV1",
        "IceWizardHero", "IceWizardHero_IceCube",
    ],
    "client172612006_20261207": [
        "ArcherQueen_EV1", "ArcherQueen_EV1_Ranger", "BarbarianKing", "BarrelGoblin",
        "ElectroGiant_EV1", "ElectroWizardHero", "Giant_EV1", "IceWizardHero",
        "IceWizardHero_IceCube",
    ],
}
#: Unit types a later royalesim adds to a table, by the release that adds them: royalesim 0.1.53
#: plays the Hero Electro Wizard on the 16.635 table, whose surge is a type of its own.
TABLE_UNITS_ADDED = {
    "client160635007_20261103": {(0, 1, 53): ["ElectroWizardHero"]},
}
#: The 15.535 table's unit types a table does not say: none of the later tables says SantaPresent.
TABLE_LACKS_UNITS = {
    "client160635007_20261103": ["SantaPresent"],
    "client172612006": ["SantaPresent"],
    "client172612006_20261207": ["SantaPresent"],
}
#: The 15.535 table's unit types a table lacked until a royalesim release, by that release:
#: royalesim 0.1.67 plays the Evo Lumberjack on the 17.456 table, and its rage ghost and its
#: evolved form are types the 15.535 table already says. A pin of the 15.535 table's vocabulary
#: appends nothing for them; a pin of 0.1.66's 17.456 vocabulary must append both.
TABLE_LACKED_UNTIL = {
    "client172612006": {(0, 1, 67): ["RageBarbarianEvoGhost", "RageBarbarian_EV1"]},
}
#: The release that first plays a table newer than this package's oldest royalesim (0.1.64). An
#: older royalesim refuses the table, which is what the tests expect of it there. (Read from
#: royalesim's CHANGELOG: the tests were run on 0.1.64, 0.1.66 and 0.1.67, not on 0.1.65.)
TABLE_SINCE = {"client172612006": (0, 1, 65), "client172612006_20261207": (0, 1, 68)}
#: The client whose ``client_overrides`` a table needs beside ``cards.CARD_TABLE``: the 17.456
#: table's buffs give their values per hit, which only status.BUFF_PULSE_AMOUNT per_pulse reads.
TABLE_CLIENT = {"client172612006": "17.456", "client172612006_20261207": "17.456-20261207"}
#: The arms of a client's ``client_overrides`` that hold no value table. royalesim 0.1.69 adds two
#: combat arms to both 17.456 clients (a shot at a lost target, a straight shot's range end), and
#: 0.1.71 seven more: when a sub-tick delay rounds, a held unit's retarget wait, a scheduled or
#: spawned unit's first update, a barrage's landing phase, the order of a level set's heal and
#: rescale, and how long a projectile holds. 0.1.72 adds 32: when, where and from which point a
#: pull, a dash, a warp, a spin, a splash, a ring of spawned units and the like happen (read one by
#: one in its ledger). 0.1.73 adds 4 more: when a stunned Bandit steers round others, where a pushed
#: leap lands, and when and which way a tunneller that has come up looks round. 0.1.74 adds 14 and
#: 0.1.75 8 more, each read one by one in the ledger: when a timed jump, a warp, a spin, a chained
#: hop, a hidden unit or a re-roll acts, what a knockback or a stun does to a jump, a slide or a
#: spawner's clock, and when a death's units, copies or Spectrals come or go. 0.1.76 adds 5: an
#: Evo Battle Ram's run-up through its recoil, a dasher's retarget, a Hero Bowler's near shell, an
#: Evo Tesla's ring and a Rage's lapse on a ghost. Each names a rule; no unit's stats move with
#: them, so no alias pair can split on them.
CLIENT_ARMS_WITHOUT_VALUES = {
    "cards.CARD_TABLE",
    "status.BUFF_PULSE_AMOUNT",
    "combat.LOST_TARGET_SHOT",
    "combat.STRAIGHT_SHOT_RANGE_END",
    "actions.SUB_TICK_DELAY_ROUNDING",
    "combat.RETARGET_WAIT_WHILE_HELD",
    "spawner.SCHEDULED_UNIT_FIRST_UPDATE",
    "spawner.SPAWNED_FIRST_STEP",
    "spells.BARRAGE_LANDING_PHASE",
    "status.LEVEL_SET_HEAL_ORDER",
    "targeting.PROJECTILE_HOLD_SCOPE",
    # royalesim 0.1.72
    "collision.ARC_PULL_CONTACT",
    "combat.CAGE_CAPTIVE_DRAG",
    "combat.DASH_STAND_KNOCK",
    "combat.HIT_STARTED_FLAG",
    "combat.SIEGE_ENTRY_PICK",
    "combat.SPIN_GUARD_START",
    "combat.SURGE_END_WITHOUT_RECOVERY",
    "combat.TROOP_SPLASH_BUILDING_REACH",
    "combat.WARP_RETURN_FREE",
    "combat.WARP_RETURN_START",
    "combat.WARP_WALK_STEP",
    "formation.EXPLICIT_OFFSETS_FRAME",
    "formation.LINE_SIDE_MARGIN",
    "hide.DRILL_PENDING_LINE",
    "knockback.CREATION_KNOCK_BODY",
    "pathfinding.REPLAN_DROP_SEGMENT",
    "spawner.DEATH_RING_DIRECTION",
    "spawner.FIRST_STEP_DYING_CONTACT",
    "spawner.LIFE_STATE_AIM_FILTER",
    "spawner.LIFE_STATE_AIM_ON_HOLD",
    "spells.AREA_SPAWNED_AREA_START",
    "spells.ATTACHED_AREA_TIMING",
    "spells.CAPTURE_ROLL_STRIKES",
    "status.ARC_PULL_CLOCK",
    "status.ARC_PULL_LANDING",
    "status.DAMAGE_MULTIPLIER_LAST_TICK",
    "status.HIT_STUN_PRESS_START",
    "status.LEVEL_SET_PHASE",
    "status.SQUAD_MEMBER_CAST",
    "targeting.KEEP_TARGET_CAST_SEARCH",
    "targeting.NEWBORN_FIRST_TARGET",
    "targeting.SIGHT_CLIP_BEHIND",
    # royalesim 0.1.73
    "collision.STUNNED_DASHER_AVOIDANCE",
    "movement.PUSHED_JUMP_GOAL",
    "movement.SPAWN_PATHFIND_SURFACE_AVOIDANCE",
    "movement.SPAWN_PATHFIND_SURFACE_FACING",
    # royalesim 0.1.74
    "combat.SPIN_DEAD_TARGET_STEP",
    "combat.TIMED_JUMP_ARRIVAL",
    "combat.TIMED_JUMP_KNOCK",
    "combat.WARP_HIDING",
    "spawner.EVO_COPY_COUNT",
    "spawner.HIT_HOLD_START",
    "spawner.ICE_KILL_ON_FIND",
    "spawner.SPECTRALS_AFTER_GENERAL",
    "spells.CAPTURE_DRAG",
    "spells.GHOST_PAIR_AREA_BIRTH",
    "status.BUFF_DEATH_SPAWN_KAMIKAZE",
    "status.WARP_BACK_LANDING",
    "targeting.REHIDE_CANCEL_CLOCK",
    "transform.SWITCH_AVOIDANCE_OFFSET",
    # royalesim 0.1.75
    "collision.SELF_PULL_BODY",
    "combat.CHAIN_HOP_SPECTRAL",
    "hide.HIDING_DAMAGE_WINDOW",
    "knockback.DEATH_SLIDE_KNOCK",
    "pathfinding.HELD_PRESS_ROUTE",
    "spawner.FLAG_WATER_POINT",
    "spells.REROLL_HIDE_WINDOW",
    "spells.REROLL_MOVE_PHASE",
    # royalesim 0.1.76
    "charge.RAM_RECOIL_RUN_UP",
    "combat.DASH_STAND_RETARGET",
    "combat.SIEGE_NEAR_START",
    "hide.RING_ON_RISE",
    "status.RAGE_GHOST_LAPSE",
}
#: Each table's whole unit list as ``unit_ids_digest(list, None)``, by the release that first
#: says it (the newest entry at or below the installed royalesim holds), measured on the
#: royalesim wheels. The lists above are stated against the 15.535 table's, and this states
#: that one and each whole list, so a release that adds or drops a type in every table at once
#: fails, naming the release. The 17.456 table's 0.1.65 entry was measured on 0.1.66.
TABLE_UNIT_DIGESTS = {
    "client15535": {(0, 1, 64): "cd28b38c15a42542"},
    "client160635007_20261103": {(0, 1, 64): "2d172507a9bc0e16"},
    "client172612006": {(0, 1, 65): "66aa7bbc1de270c8", (0, 1, 67): "e1facdf768d2010e"},
    "client172612006_20261207": {(0, 1, 68): "0c5935c9d1cb099d"},
}


def _stated_digest(table: str, have: tuple[int, ...] | None = None) -> str:
    """``TABLE_UNIT_DIGESTS[table]`` on royalesim ``have`` (the installed one when None)."""
    have = have or _royalesim_version()
    held = [since for since in TABLE_UNIT_DIGESTS[table] if since <= have]
    assert held, f"no unit list is stated for {table} on royalesim {have}"
    return TABLE_UNIT_DIGESTS[table][max(held)]


def _extras(table: str, have: tuple[int, ...] | None = None) -> list[str]:
    """``TABLE_EXTRA_UNITS[table]`` with what royalesim ``have`` (the installed one when None)
    adds, in the engine's order (by name). Each release's names are stated here, never read back
    from the engine."""
    have = have or _royalesim_version()
    names = list(TABLE_EXTRA_UNITS[table])
    for since, added in TABLE_UNITS_ADDED.get(table, {}).items():
        if have >= since:
            names += added
    return sorted(names)


def _lacks(table: str, have: tuple[int, ...] | None = None) -> list[str]:
    """The 15.535 table's unit types that ``table`` does not say on royalesim ``have`` (the
    installed one when None), in the engine's order (by name). Stated here, as ``_extras``."""
    have = have or _royalesim_version()
    names = list(TABLE_LACKS_UNITS.get(table, []))
    for until, lacked in TABLE_LACKED_UNTIL.get(table, {}).items():
        if have < until:
            names += lacked
    return sorted(names)


def _plays(table: str) -> bool:
    """Whether the installed royalesim plays ``table`` (``TABLE_SINCE``)."""
    return _royalesim_version() >= TABLE_SINCE.get(table, (0,))


def _tables_played() -> set[str]:
    """The card tables every build of the installed royalesim plays: the 15.535 and 16.635 ones
    on each royalesim this package takes, and each of ``TABLE_SINCE`` from its release. (A build
    from a RoyaleSim checkout also plays the 16.402 one, which a wheel carries no copy of.)"""
    return {"client15535", "client160635007_20261103", *(t for t in TABLE_SINCE if _plays(t))}


def _refuses(table: str) -> None:
    """A royalesim older than ``table`` (``TABLE_SINCE``) refuses it: its client by name, and the
    table alone by its arm."""
    from royalegym.rust_engine import RustEngine, client_overrides

    client = TABLE_CLIENT[table]
    with pytest.raises(ValueError, match=re.escape(f'client "{client}"')):
        client_overrides(client)
    with pytest.raises(ValueError, match=table):
        RustEngine(calibration_overrides={"cards.CARD_TABLE": table})


#: The types the Season 88 table (client160402017_20261019, royalesim 0.1.40; removed in 0.1.65)
#: said beyond the 15.535 table's: a pin taken on it keeps these ids, ``Giant_EV1`` then after them.
SEASON_88_EXTRA_UNITS = [
    "BarrelGoblin", "ElectroGiant_EV1", "IceWizardHero", "IceWizardHero_IceCube",
]


def _on_table(table: str):
    """RustEngine on card table ``table``: the table alone, or its client's ``client_overrides``
    (``TABLE_CLIENT``), which name the table."""
    from royalegym.rust_engine import RustEngine, client_overrides

    if table in TABLE_CLIENT:
        overrides = client_overrides(TABLE_CLIENT[table])
        assert overrides["cards.CARD_TABLE"] == table, overrides
        return RustEngine(calibration_overrides=overrides)
    return RustEngine(calibration_overrides={"cards.CARD_TABLE": table})


def _pinned_env(engine, pin: list[str]) -> ClashParallelEnv:
    return ClashParallelEnv(engine, obs_builder=SpatialObsBuilder(
        card_identity=True, unit_identity=True, unit_names=pin))


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
@pytest.mark.parametrize("table", sorted(TABLE_EXTRA_UNITS))
def test_each_client_table_says_the_unit_types_the_changelog_names(table: str) -> None:
    """The table's whole list, in the engine's order (by name), is the 15.535 table's less the
    names it lacks (``_lacks``) with these names added (``_extras``), and the 15.535 table's
    vocabulary with them appended is a pin that binds on the table, so a run pinned on the
    15.535 table (the default until royalesim 0.1.65) moves to it by appending them. Both whole
    lists are the ones stated for the release (``TABLE_UNIT_DIGESTS``). A royalesim older than
    the table refuses it (``TABLE_SINCE``)."""
    if not _plays(table):
        _refuses(table)
        return
    base = _on_table("client15535").unit_types()
    assert unit_ids_digest(base, None) == _stated_digest("client15535"), len(base)
    engine = _on_table(table)
    said = engine.unit_types()
    assert unit_ids_digest(said, None) == _stated_digest(table), len(said)
    assert [n for n in said if n not in base] == _extras(table)
    assert [n for n in base if n not in said] == _lacks(table)
    assert said == sorted(said)
    pin = [*base, *_extras(table)]
    env = _pinned_env(engine, pin)
    env.reset(seed=1)
    assert env.obs_builder.config()["unit_names"] == pin
    assert env.obs_builder.unit_ids_digest == unit_ids_digest(pin, None)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_on_the_16635_table_the_evo_giant_plays_and_a_pin_without_its_type_is_refused() -> None:
    """royalesim 0.1.44 lets the Giant's evolution be played on the 16.635 table, and its unit
    type sits among the others by name, so every later engine index moves by one (as 0.1.53's
    ElectroWizardHero does again). A pin taken on an earlier table lacks the types and is refused
    by name until the names are appended."""
    engine = _on_table("client160635007_20261103")
    giant = next(c for c in engine.cards() if c.name == "Giant")
    assert giant.evo_cycle > 0, giant
    earlier = [*_on_table("client15535").unit_types(), *SEASON_88_EXTRA_UNITS]
    missing = [n for n in _extras("client160635007_20261103") if n not in earlier]
    assert "Giant_EV1" in missing
    with pytest.raises(ValueError, match=re.escape(f"lacks: {missing}")):
        _pinned_env(engine, earlier)
    _pinned_env(engine, [*earlier, *missing]).reset(seed=1)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_on_the_17456_table_the_lumberjack_evolves_and_a_pin_without_its_types_is_refused():
    """royalesim 0.1.67 gives the Lumberjack (card RageBarbarian) its evolution on the 17.456
    table: its rage ghost and its evolved form become unit types there, among the others by name,
    so every later engine index moves by two. A pin of 0.1.66's 17.456 vocabulary (the list
    ``TABLE_UNIT_DIGESTS`` states for it) lacks them and is refused by name until they are
    appended. On 0.1.65 and 0.1.66 that vocabulary is the table's and the Lumberjack has no
    evolution; before 0.1.65 the table is refused."""
    table = "client172612006"
    if not _plays(table):
        _refuses(table)
        return
    engine = _on_table(table)
    lumberjack = next(c for c in engine.cards() if c.name == "RageBarbarian")
    base = _on_table("client15535").unit_types()
    before = (0, 1, 66)
    earlier = sorted(({*base} - {*_lacks(table, before)}) | {*_extras(table, before)})
    assert unit_ids_digest(earlier, None) == _stated_digest(table, before), len(earlier)
    if _royalesim_version() <= before:
        assert lumberjack.evo_cycle == 0, lumberjack
        assert engine.unit_types() == earlier
        return
    assert lumberjack.evo_cycle == 2, lumberjack
    missing = [n for n in engine.unit_types() if n not in earlier]
    assert missing == TABLE_LACKED_UNTIL[table][(0, 1, 67)]
    with pytest.raises(ValueError, match=re.escape(f"lacks: {missing}") + ".*append"):
        _pinned_env(engine, earlier)
    _pinned_env(engine, [*earlier, *missing]).reset(seed=1)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_on_the_season_90_table_the_archer_queen_evolves_and_a_pin_without_her_types_is_refused():
    """royalesim 0.1.68's Season 90 table (``client_overrides("17.456-20261207")``) gives the
    Archer Queen, a champion, her evolution: her evolved form and its Rangers become unit types
    there, right after ArcherQueen by name, so every later engine index moves by two. The 17.456
    table keeps her with no evolution and its list does not move. A pin of the 17.456 table's
    vocabulary lacks the two types on the new table and is refused by name until it appends
    them. Before 0.1.68 the new table is refused."""
    table = "client172612006_20261207"
    if not _plays(table):
        _refuses(table)
        return
    engine = _on_table(table)
    queen = next(c for c in engine.cards() if c.name == "ArcherQueen")
    assert queen.champion, queen
    assert queen.evo_cycle == 1, queen
    plain = _on_table("client172612006")
    assert next(c for c in plain.cards() if c.name == "ArcherQueen").evo_cycle == 0
    earlier = plain.unit_types()
    assert unit_ids_digest(earlier, None) == _stated_digest("client172612006"), len(earlier)
    said = engine.unit_types()
    missing = [n for n in said if n not in earlier]
    assert missing == ["ArcherQueen_EV1", "ArcherQueen_EV1_Ranger"]
    assert [n for n in earlier if n not in said] == []
    at = said.index("ArcherQueen")
    assert said[at + 1 : at + 3] == missing
    with pytest.raises(ValueError, match=re.escape(f"lacks: {missing}") + ".*append"):
        _pinned_env(engine, earlier)
    _pinned_env(engine, [*earlier, *missing]).reset(seed=1)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_on_the_season_90_table_the_archer_queens_cloak_group_gains_her_evolutions_rows():
    """On the Season 90 table the Archer Queen's cloak buff (``buff_kinds()``) is a group with
    her evolution's and her Rangers' rows, and every other kind is the 17.456 table's. The two
    new names sort right after ``ArcherQueenRapid``, so with no pin every buff name after it
    takes an id two higher. A ``buff_names`` pin of the 17.456 table's vocabulary lacks them
    and is refused by name until it appends them; appended, no pinned id moves, and the group
    writes ``ArcherQueenRapid``'s."""
    from royalegym.action import TileActionParser
    from royalegym.obs import EntityListObsBuilder, buff_vocabulary

    table = "client172612006_20261207"
    if not _plays(table):
        _refuses(table)
        return
    engine = _on_table(table)
    kinds, before = engine.buff_kinds(), _on_table("client172612006").buff_kinds()
    group = "ArcherQueenRapid|ArcherQueen_EV1_Rapid_Buff|ArcherQueen_EV1_Ranger_Rapid"
    assert sorted(kinds) == sorted(group if k == "ArcherQueenRapid" else k for k in before)
    earlier, _ = buff_vocabulary(before)
    names, _ = buff_vocabulary(kinds)
    added = ["ArcherQueen_EV1_Ranger_Rapid", "ArcherQueen_EV1_Rapid_Buff"]
    at = names.index("ArcherQueenRapid")
    assert names[at + 1 : at + 3] == added
    assert [n for n in names if n not in added] == earlier
    parser = TileActionParser()
    parser.bind(engine)
    with pytest.raises(ValueError, match=re.escape(f"lacks: {added}") + ".*append"):
        EntityListObsBuilder(unit_buffs=True, buff_names=earlier).bind(engine, parser)
    pin = [*earlier, *added]
    builder = EntityListObsBuilder(unit_buffs=True, buff_names=pin)
    builder.bind(engine, parser)
    assert builder.config()["buff_names"] == pin
    _, ids = buff_vocabulary(kinds, pin)
    assert ids[group] == earlier.index("ArcherQueenRapid") + 1


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_one_pin_of_every_table_the_engine_plays_fits_unit_ids_uint8() -> None:
    """unit_ids is uint8, and binding refuses a vocabulary past its 256 values (UNIT_ID_OFFSET of
    them name no unit). A run that moves between tables keeps one pin: the 15.535 table's
    vocabulary with each later table's new types appended, in ``protocol.CARD_TABLES`` order. That
    pin, of every table ``protocol.CARD_TABLES`` names that the installed royalesim has a copy of,
    binds on each of them, so a release whose tables together cross 256 values fails here before
    a user's pin is refused."""
    from royalegym.protocol import CARD_TABLES
    from royalegym.rust_engine import engine_card_table

    engines = {}
    for table in CARD_TABLES:
        if engine_card_table(table) == (None, None):
            continue  # this engine has no copy of the table, and refuses its arm
        engines[table] = _on_table(table)
    assert _tables_played() <= set(engines), sorted(engines)
    pin: list[str] = []
    for engine in engines.values():
        pin += [n for n in engine.unit_types() if n not in pin]
    room = int(np.iinfo(np.uint8).max) + 1
    assert len(pin) + UNIT_ID_OFFSET <= room, (
        f"the tables {sorted(engines)} say {len(pin)} unit types together: one pin of them needs "
        f"{len(pin) + UNIT_ID_OFFSET} unit_ids values and uint8 holds {room}"
    )
    for table, engine in engines.items():
        env = _pinned_env(engine, pin)
        env.reset(seed=1)
        assert env.observation_space("blue")["unit_ids"].high.max() == len(pin), table
        assert env.obs_builder.config()["unit_names"] == pin, table


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_a_pin_past_uint8_is_refused_by_the_pins_size() -> None:
    """A pin may name more types than the engine says (a superset pin), so the refusal past
    uint8 counts the vocabulary's names, here the pin's, which are what overflow, and says the
    pin made them, with the engine's count beside them. A pin one name shorter binds."""
    engine = _on_table("client15535")
    said = engine.unit_types()
    room = int(np.iinfo(np.uint8).max) + 1
    fits = [*said, *(f"Planted{i}" for i in range(room - UNIT_ID_OFFSET - len(said)))]
    env = _pinned_env(engine, fits)
    env.reset(seed=1)
    assert env.observation_space("blue")["unit_ids"].high.max() == room - 1
    over = [*fits, "PlantedOver"]
    want = (
        f"unit_ids needs {room + 1} values for {len(over)} unit names ({len(over)} pinned; the "
        f"engine says {len(said)}) and uint8 holds {room}"
    )
    with pytest.raises(ValueError, match=re.escape(want)):
        _pinned_env(engine, over)


class _WideMock(UnitTypedMock):
    """UnitTypedMock that says ``extra`` more unit types than UNITS, past uint8's room."""

    extra = 300

    def unit_types(self) -> list[str]:
        return [*UNITS, *(f"Extra{i:03d}" for i in range(self.extra))]


def test_the_uint8_refusal_names_what_made_the_vocabulary() -> None:
    """Past uint8, the refusal names the vocabulary's size and what made it: aliases with no pin
    say only the aliased names they drop, a pin equal to the engine's list is no pin, and a
    pin's aliases are named even where the pin less them is the engine's count."""
    engine = _WideMock()
    said = engine.unit_types()
    aliases = {"Extra000": "Extra001", "Extra002": "Extra003"}
    cases = [
        ({}, f"for {len(said)} unit names and uint8"),
        ({"unit_aliases": aliases},
         f"for {len(said) - 2} unit names (less 2 aliased; the engine says {len(said)})"),
        ({"unit_names": said, "unit_aliases": aliases},
         f"for {len(said) - 2} unit names (less 2 aliased; the engine says {len(said)})"),
        ({"unit_names": [*said, "Pinned0", "Pinned1"], "unit_aliases": aliases},
         f"for {len(said)} unit names ({len(said) + 2} pinned, less 2 aliased; the engine says "
         f"{len(said)})"),
    ]
    for builder, want in cases:
        with pytest.raises(ValueError, match=re.escape(want)):
            _env(engine=engine, **builder)
