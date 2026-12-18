"""The engine's whole export (``RustEngine.set_state_extras``, royalesim 0.1.73 on).

WHAT COULD GO WRONG, and what would show it. The rows are arrays decoded by position, so a column
read one place off raises nothing (``check_extra_layouts`` and the distinct-value rows below). The
extra row types are other types than the plain ones, so a trace that kept them would not equal its
own copy from disk. A point left in the first seat's frame would show one seat a landing spot on
the wrong side of the board. And none of it may reach a reader that did not ask.
"""

from __future__ import annotations

import json
import types
import typing

import msgspec
import numpy as np
import pytest

from royalegym import MatchSetup, MockEngine, ReplayRecorder, load_trace, make_env, save_trace
from royalegym.protocol import (
    AreaRow,
    ArrowRow,
    BattleExtraState,
    BattleState,
    BuffRow,
    ButtonWindow,
    EntityExtraState,
    EntityState,
    HandPlay,
    PlayerExtraState,
    PlayerState,
    ProjectileExtraState,
    ProjectileState,
    SpellExtraState,
    SpellState,
    mirror_state,
    plain_rows,
)
from royalegym.rust_engine import (
    CORE_IMPORT_ERROR,
    EXTRA_CODE_LISTS,
    EXTRA_LAYOUTS,
    check_extra_layouts,
    core_available,
)

#: The columns whose value is not an integer, and one value of each as the engine writes it.
OTHER = {
    "buff_rows": [["Rage", 1000, 0, 0], ["Poison", 0, 250, -7]],
    # Heights: under the ground, and what a card table without the columns says.
    "arrows": [[1, 2, 3, 4, 5, -70, -8], [6, 7, 8, 9, 10, None, None]],
    "buff_row": None,
    "facing": [3, 4],
    "buffs": [["Rage", 1000], ["Poison", 5]],
    "footprint": None,
}
READ = {
    "buff_rows": (BuffRow("Rage", 1000, 0, 0), BuffRow("Poison", 0, 250, -7)),
    "arrows": (ArrowRow(1, 2, 3, 4, 5, -70, -8), ArrowRow(6, 7, 8, 9, 10, None, None)),
    "facing": (3, 4),
    "buffs": (("Rage", 1000), ("Poison", 5)),
}
BOOLS = {"flying"}


def _distinct(struct):
    """A row of ``struct`` as JSON values, each integer its own column's number + 100."""
    return [
        True if f in BOOLS else OTHER.get(f, 100 + i)
        for i, f in enumerate(struct.__struct_fields__)
    ]


def _fake_core(**changes):
    """An engine module that exports exactly the lists this package reads."""
    plain = {"ENTITY_FIELDS": EntityState, "PROJECTILE_FIELDS": ProjectileState,
             "SPELL_FIELDS": SpellState}
    out = {}
    for base, export, struct in EXTRA_LAYOUTS:
        ours = list(struct.__struct_fields__)
        at = 0
        if base is not None:
            own = list(plain[base].__struct_fields__)
            at = own.index("unit_type") + 1 if base == "ENTITY_FIELDS" else len(own)
            out[base] = ours[:at]
        out[export] = ours[at:]
    out.update(changes)
    return types.SimpleNamespace(**{k: v for k, v in out.items() if v is not None})


@pytest.mark.parametrize(("struct", "plain"), [
    (EntityExtraState, EntityState), (ProjectileExtraState, ProjectileState),
    (SpellExtraState, SpellState),
])
def test_each_column_lands_in_its_own_field_and_the_plain_row_is_the_first_part(struct, plain):
    row = _distinct(struct)
    raw = msgspec.json.encode(row)
    got = msgspec.json.decode(raw, type=struct)
    for i, f in enumerate(struct.__struct_fields__):
        want = True if f in BOOLS else READ.get(f, None if f in OTHER else 100 + i)
        assert getattr(got, f) == want, f
    # The plain reader takes the same row and drops the rest, and so does plain_rows.
    read = msgspec.json.decode(raw, type=plain)
    assert type(read) is plain
    assert plain_rows([got], plain) == [read]
    n = len(plain.__struct_fields__)
    assert struct.__struct_fields__[:n] == plain.__struct_fields__
    assert len(struct.__struct_fields__) > n
    # A plain row read as the bigger one: every added value is "not said".
    bare = msgspec.json.decode(msgspec.json.encode(row[:n]), type=struct)
    assert all(getattr(bare, f) is None for f in struct.__struct_fields__[n:])


def test_a_later_engine_may_add_to_the_rows_inside_a_row():
    """Each small row below is inside another, where one value too many would stop every state()."""
    for owner, field, row, want in (
        (EntityExtraState, "buff_rows", ["Rage", 1000, 0, 0], BuffRow("Rage", 1000, 0, 0)),
        (SpellExtraState, "arrows", [1, 2, 3, 4, 5, 6, 7], ArrowRow(1, 2, 3, 4, 5, 6, 7)),
        (PlayerExtraState, "hand_plays", ["Knight_hero", 2], HandPlay("Knight_hero", 2)),
        (PlayerExtraState, "ability_windows", [3, 0], ButtonWindow(3, 0)),
    ):
        kind = typing.get_type_hints(owner)[field]
        for sent in (row, [*row, "later"]):
            got = msgspec.json.decode(msgspec.json.encode([sent]), type=kind)
            assert list(got) == [want], field
    plays = typing.get_type_hints(PlayerExtraState)["hand_plays"]
    assert msgspec.json.decode(b'[null,["Knight",0]]', type=plays) == [None, HandPlay("Knight", 0)]


def test_the_layout_check_takes_what_it_can_read_and_refuses_the_rest():
    check_extra_layouts(_fake_core())
    good = vars(_fake_core())
    for base, export, _ in EXTRA_LAYOUTS:
        cols = good[export]
        # Values added at the end are dropped; that engine runs.
        check_extra_layouts(_fake_core(**{export: [*cols, "next_one"]}))
        with pytest.raises(ValueError, match=r"0\.1\.73"):
            check_extra_layouts(_fake_core(**{export: None}))
        bad = {
            "swapped": [cols[1], cols[0], *cols[2:]],
            "one short": cols[:-1],
            "one put in before the last": [*cols[:-1], "next_one", cols[-1]],
            "renamed": [*cols[:-1], cols[-1] + "_now"],
        }
        for what, theirs in bad.items():
            print(export, what)
            with pytest.raises(ValueError, match="BY POSITION"):
                check_extra_layouts(_fake_core(**{export: theirs}))
        if base is not None:
            # A column its plain row gained would put every later one a place late.
            with pytest.raises(ValueError, match="BY POSITION"):
                check_extra_layouts(_fake_core(**{base: [*good[base], "grown"]}))


def _mock_state(seed=5, ticks=200):
    eng = MockEngine()
    env = make_env(engine=eng)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    while eng.state().tick < ticks:
        acts = {a: int(rng.choice(np.flatnonzero(obs[a]["action_mask"]))) for a in env.agents}
        obs, *_ = env.step(acts)
    return eng


def _grown(s: BattleState, w: int, h: int) -> BattleExtraState:
    """``s`` as the whole export would give it, with a point in every column that holds one."""
    ents = [
        EntityExtraState(
            **{f: getattr(e, f) for f in EntityState.__struct_fields__},
            land_x=1000 + i if i % 2 else -1, land_y=2000 + i if i % 2 else -1, life_ms=i,
            buff_rows=(),
        )
        for i, e in enumerate(s.entities)
    ]
    spells = [
        SpellExtraState(0, 3, 0, 10, 20, 30, 40, 1, 0, 0, 0, 2, 11, 0, uid=4,
                        arrows=(ArrowRow(10, 20, 30, 40, 2, 70, -8),
                                ArrowRow(11, 21, 31, 41, 3, 70, -8))),
        SpellExtraState(1, 5, 2, 50, 60, 50, 60, 9, 0, 0, 0, -1, 11, 0, uid=5, arrows=()),
    ]
    shots = [ProjectileExtraState(1, 5, 6, 7, 8, -1, 0, 2, uid=6, firer_uid=0, ticks_left=3)]
    players = [
        PlayerExtraState(**{f: getattr(p, f) for f in PlayerState.__struct_fields__},
                         refill_ms=100 * p.team, ability_windows=[ButtonWindow(p.team, 0)])
        for p in s.players
    ]
    return BattleExtraState(
        s.tick, s.tick_ms, s.regular_ticks, s.overtime_ticks, s.elixir_rate, s.overtime, players,
        ents, s.game_over, s.winner, spells, shots, tiebreak=0,
        areas=[AreaRow(5, 1, 0, 3, 100, 200, 100, 200, 50, 0, 0, 9, -1, 0, 70, -8),
               AreaRow(11, 1, 1, 3, 100, 200, w, h, 0, 0, 0, 9, 2, 1, 70, -8)],
    )


def test_the_other_seat_sees_every_point_turned():
    eng = _mock_state()
    arena = eng.arena()
    w, h = arena.width, arena.height
    s = _grown(eng.state(), w, h)
    m = mirror_state(arena, s)
    assert type(m) is BattleExtraState
    for a, b in zip(s.entities, m.entities, strict=True):
        assert (b.land_x, b.land_y) == (
            (-1, -1) if a.land_x < 0 else (w - a.land_x, h - a.land_y))
        assert (b.life_ms, b.uid, b.team) == (a.life_ms, a.uid, 1 - a.team)
    assert m.spells[0].arrows == (ArrowRow(w - 10, h - 20, w - 30, h - 40, 2, 70, -8),
                                  ArrowRow(w - 11, h - 21, w - 31, h - 41, 3, 70, -8))
    assert m.areas == [
        AreaRow(5, 1, 1, 3, w - 100, h - 200, w - 100, h - 200, 50, 0, 0, 9, -1, 0, 70, -8),
        AreaRow(11, 1, 0, 3, w - 100, h - 200, 0, 0, 0, 0, 0, 9, 2, 1, 70, -8),
    ]
    assert [p.refill_ms for p in m.players] == [100, 0]
    assert mirror_state(arena, m) == s
    # The plain part turns as the plain state does.
    plain = mirror_state(arena, eng.state())
    assert plain_rows(m.entities, EntityState) == plain.entities
    assert mirror_state(arena, plain) == eng.state()


class GrownMock(MockEngine):
    """MockEngine with a state of the bigger row types."""

    def state(self):
        s = super().state()
        return _grown(s, 18, 32) if self.grown else s

    grown = True


def test_a_trace_holds_the_plain_row_types_whoever_asked_for_more(tmp_path):
    traces = []
    for grown in (True, False):
        eng = GrownMock()
        eng.grown = grown
        rec = ReplayRecorder()
        env = make_env(engine=eng, recorder=rec)
        env.reset(seed=3)
        for _ in range(5):
            env.step({"blue": 0, "red": 0})
        traces.append(rec.trace)
    big, small = traces
    assert len(big.frames) == len(small.frames) > 3
    for f, g in zip(big.frames, small.frames, strict=True):
        assert f.entities == g.entities
        assert {type(e) for e in f.entities} == {EntityState}
        assert [type(x) for x in (*f.spells, *f.projectiles)] == [
            SpellState, SpellState, ProjectileState]
    path = tmp_path / "t.msgpack"
    save_trace(big, path)
    assert load_trace(path).frames == big.frames


# --- the engine -------------------------------------------------------------------------------


def _has_073() -> bool:
    if not core_available():
        return False
    import royalesim

    return hasattr(royalesim, "AREA_FIELDS")


needs_073 = pytest.mark.skipif(
    not _has_073(),
    reason=str(CORE_IMPORT_ERROR) if not core_available() else
    "royalesim before 0.1.73 has no whole export",
)
#: The battles the engine tests play. SPELLS: buffs, volleys, spawners, an Inferno. FORMS: what only
#: a hero, a champion or an evolution makes (buttons, areas, ability phases), a hook, and shots
#: that are not homing.
SPELLS = {"deck": [
    ["IceWizard", "Arrows", "Rage", "Witch", "MegaKnight", "Zap", "HogRider", "Poison"],
    ["Tombstone", "GoblinHut", "Assassin", "Lightning", "InfernoDragon", "Bats", "Tesla",
     "Graveyard"],
]}
FORMS = {"deck": ["Knight", "ArcherQueen", "Fisherman", "Tesla", "Bowler", "Princess",
                  "ElectroDragon", "Skeletons"], "heroes": ["Knight"], "evolved": ["Tesla"]}
BATTLES = ((SPELLS, 2), (SPELLS, 6), (FORMS, 2), (FORMS, 3))
#: The royalesim whose export this version reads whole. A later one may add to it.
WHOLE_UP_TO = (0, 1, 73)


def _engine(**kw):
    from royalegym.rust_engine import RustEngine

    return RustEngine(**kw)


#: What royalesim 0.1.71 and 0.1.72 lack of the whole export, which royalegym runs on too.
ADDED_IN_073 = ("PROJECTILE_EXTRA_FIELDS", "SPELL_EXTRA_FIELDS", "BUFF_ROW_FIELDS", "ARROW_FIELDS",
                "AREA_FIELDS", "ABILITY_WINDOW_FIELDS")


class _WithoutUnitBases:
    """A battle that answers as one before royalesim 0.1.73 does: no ``unit_bases_json``."""

    def __init__(self, battle):
        self._battle = battle

    def __getattr__(self, name):
        if name == "unit_bases_json":
            raise AttributeError(name)
        return getattr(self._battle, name)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_an_engine_without_the_export_refuses_by_name_and_goes_on(monkeypatch):
    eng = _engine()
    if _has_073():
        # Every engine CI installs has the export now, so an older one is made of this one: the
        # lists and the method royalesim 0.1.73 added are taken away, and the rest is the engine.
        import royalegym.rust_engine as rust_engine

        for name in ADDED_IN_073:
            monkeypatch.delattr(rust_engine._core, name)
        assert not _has_073()
        eng._battle = _WithoutUnitBases(eng._battle)
    eng.reset(1, MatchSetup(decks=[list(range(8)), list(range(8))]))
    before = eng.state()
    with pytest.raises(ValueError, match=r"0\.1\.73"):
        eng.set_state_extras(True)
    assert eng.state() == before
    assert type(eng.state()) is BattleState
    eng.set_state_extras(False)
    assert eng.unit_bases() is None


def _walk(eng, battle, seed, steps=260):
    """A random battle, yielding each decision's observations. A button that can be pressed is
    pressed half the time: one legal action among hundreds is hardly ever drawn."""
    env = make_env(**battle, engine=eng)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    parser = env.action_parser
    yield obs
    for _ in range(steps):
        acts = {}
        for a in env.agents:
            legal = [int(i) for i in np.flatnonzero(obs[a]["action_mask"])]
            press = [i for i in legal if i >= parser.n_actions - parser.n_buttons]
            acts[a] = press[0] if press and rng.random() < 0.5 else int(rng.choice(legal))
        obs, *_ = env.step(acts)
        if not env.agents:
            return
        yield obs


def _all_of_it() -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return tuple(int(n) for n in version("royalesim").split(".")[:3]) <= WHOLE_UP_TO
    except (PackageNotFoundError, ValueError):
        return True  # a build without its metadata: hold it to the whole


@needs_073
def test_the_engines_lists_are_the_ones_this_package_reads():
    import royalesim

    check_extra_layouts(royalesim)
    if _all_of_it():
        # That check lets the engine send more at the end. This release's is read to the last one.
        for base, export, struct in EXTRA_LAYOUTS:
            theirs = [f for x in (base, export) if x is not None for f in getattr(royalesim, x)]
            assert theirs == list(struct.__struct_fields__), export
    for column, export in EXTRA_CODE_LISTS.items():
        assert hasattr(royalesim, export), column
    eng = _engine()
    codes = eng.state_extra_codes()
    assert set(codes) == set(EXTRA_CODE_LISTS)
    assert all(names and len(set(names)) == len(names) for names in codes.values())
    bases, units = eng.unit_bases(), eng.unit_types()
    assert len(bases) == len(units)
    assert set(bases) <= set(units)
    assert any(b != u for b, u in zip(bases, units, strict=True)), "vacuous: no unit has a base"


@needs_073
def test_the_whole_export_is_the_plain_state_and_more():
    eng = _engine()
    codes, whole = eng.state_extra_codes(), _all_of_it()
    seen: dict[str, set] = {}
    buttons = areas = 0
    for _ in (x for battle, seed in BATTLES for x in _walk(eng, battle, seed)):
        plain = eng.state()
        assert type(plain) is BattleState
        eng.set_state_extras(True)
        full = eng.state()
        raw = json.loads(eng._battle.state_json(extra=True))
        eng.set_state_extras(False)
        assert type(full) is BattleExtraState
        assert plain_rows(full.spells, SpellState) == plain.spells
        assert plain_rows(full.projectiles, ProjectileState) == plain.projectiles
        # The plain state was not asked for the eight values EntityState itself can carry.
        eng.set_entity_extras(True)
        assert plain_rows(full.entities, EntityState) == eng.state().entities
        eng.set_entity_extras(False)
        # No key the engine sends is left unread.
        if whole:
            assert set(raw) - {"calibration_overrides"} <= set(BattleExtraState.__struct_fields__)
            for p in raw["players"]:
                assert set(p) <= set(PlayerExtraState.__struct_fields__)
        for rows, struct in ((full.entities, EntityExtraState), (full.spells, SpellExtraState),
                             (full.projectiles, ProjectileExtraState)):
            for r in rows:
                for f in struct.__struct_fields__:
                    v = getattr(r, f)
                    if f not in ("footprint", "buff_row"):
                        assert v is not None, (struct.__name__, f)
                    seen.setdefault(f"{struct.__name__}.{f}", set()).add(v)
        for e in full.entities:
            assert len(e.buff_rows) == len(e.buffs)
            for b, (name, _) in zip(e.buff_rows, e.buffs, strict=True):
                assert b.row in name.split("|"), (b, name)
            for f in ("spawner_state", "ability_phase", "hide_state", "held_state", "dash_state"):
                assert 0 <= getattr(e, f) < len(codes[f]), f
        for p in full.projectiles:
            assert 0 <= p.kind < len(codes["projectile_kind"])
        for a in full.areas:
            assert 0 <= a.kind < len(codes["area_kind"])
            assert a.team in (0, 1)
            seen.setdefault("AreaRow.kind", set()).add(codes["area_kind"][a.kind])
        assert 0 <= full.tiebreak < len(codes["tiebreak"])
        for p in full.players:
            assert len(p.ability_windows) == len(p.abilities) == len(p.ability_uids)
            assert all(getattr(p, f) is not None for f in PlayerExtraState.__struct_fields__)
            buttons += len(p.ability_windows)
            seen.setdefault("PlayerExtraState.refill_ms", set()).add(p.refill_ms)
        areas += len(full.areas)
    assert buttons, "vacuous: no side had an ability button"
    assert areas, "vacuous: no area on any board"
    assert {"ring", "taunt"} <= seen["AreaRow.kind"], seen["AreaRow.kind"]
    assert len(seen["PlayerExtraState.refill_ms"]) > 1, "vacuous: no hand slot was ever empty"
    moving = {k for k, v in seen.items() if len(v) > 1}
    for f in ("life_ms", "attack_ms", "hit_ticks", "next_unit_ms", "buff_rows", "stage", "speed",
              "hide_state", "deploy_total_ms", "spawner_state", "ability_phase", "cast_ticks",
              "held_by_uid", "held_state", "land_x", "taunted_by_uid", "z", "vz"):
        assert f"EntityExtraState.{f}" in moving, f"vacuous: {f} never changed"
    for f in ("uid", "firer_uid", "damage", "ticks_left", "kind", "z", "vz"):
        assert f"ProjectileExtraState.{f}" in moving, f"vacuous: {f} never changed"
    for f in ("uid", "left_ticks", "arrows", "radius"):
        assert f"SpellExtraState.{f}" in moving, f"vacuous: {f} never changed"


@needs_073
def test_a_loaded_battle_says_the_same_as_the_one_it_was_saved_from():
    eng, other = _engine(), _engine()
    eng.set_state_extras(True)
    other.set_state_extras(True)
    buffed = shots = areas = 0
    for battle, seed in BATTLES:
        for i, _ in enumerate(_walk(eng, battle, seed)):
            if i % 5:
                continue
            other.load_state(eng.save_state())
            a, b = eng.state(), other.state()
            for part in ("entities", "spells", "projectiles", "players", "areas"):
                assert getattr(b, part) == getattr(a, part), (part, a.tick)
            assert b == a
            buffed += sum(len(e.buff_rows) for e in a.entities)
            shots += len(a.projectiles)
            areas += len(a.areas)
    assert buffed > 20, "vacuous: hardly a buff on the board at any save"
    assert shots > 20, "vacuous: hardly a shot in the air at any save"
    assert areas, "vacuous: no area on the board at any save"


@needs_073
def test_a_trace_of_the_engine_is_the_one_the_eight_values_give():
    traces = []
    for ask in ("set_state_extras", "set_entity_extras"):
        eng = _engine()
        getattr(eng, ask)(True)
        rec = ReplayRecorder()
        env = make_env(**FORMS, engine=eng, recorder=rec)
        obs, _ = env.reset(seed=2)
        rng = np.random.default_rng(2)
        for _ in range(40):
            obs, *_ = env.step({
                a: int(rng.choice(np.flatnonzero(obs[a]["action_mask"]))) for a in env.agents})
        traces.append(rec.trace)
    assert traces[0].frames == traces[1].frames
    assert any(f.projectiles for f in traces[0].frames), "vacuous: no shot in any frame"


@needs_073
def test_asking_changes_neither_the_battle_nor_an_observation():
    plain, asked = _engine(), _engine()
    asked.set_state_extras(True)
    n = 0
    for a, b in zip(_walk(plain, FORMS, 2, 120), _walk(asked, FORMS, 2, 120), strict=True):
        assert plain.state_hash() == asked.state_hash()
        for agent in a:
            for key in a[agent]:
                assert np.array_equal(a[agent][key], b[agent][key]), (agent, key)
        n += 1
    assert n > 100
    assert type(asked.state()) is BattleExtraState
