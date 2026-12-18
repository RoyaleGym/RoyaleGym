"""A declaration of the fields a state does not say (``protocol.UNREAD_FIELDS_KEY``), and the
values that mean "did not say" (``protocol.NOT_SAID``).

WHAT COULD GO WRONG, and what would show it. A declaration naming a field no row has would mark
nothing and pass unnoticed: the check refuses it by name. A ``NOT_SAID`` value the engine also
sends as a real one would turn real values into "not read" for whoever trusts the table: a played
battle must never show one. And a table entry that is not the field's own default would say that
something other than an engine without the field means "not said".

SKIPS
    The played battle needs the engine. Not a pass without it.
"""

from __future__ import annotations

import re

import msgspec
import numpy as np
import pytest

from royalegym import make_env
from royalegym.protocol import (
    DECLARED_TYPES,
    NOT_SAID,
    UNREAD_FIELDS_BY_KEY,
    UNREAD_FIELDS_KEY,
    check_unread_fields,
)
from royalegym.rust_engine import CORE_IMPORT_ERROR, core_available

#: What a reader of the 17.456 client did not read on 2026-12-18.
LIVE_1218 = {
    "EntityState": ["deploy_ticks", "stun_ticks", "knockback_ticks", "attack_phase", "facing",
                    "buffs", "mount_uid", "charge", "ability_ticks", "dash_state"],
    "PlayerState": ["hand_costs", "pending", "pending_cost", "abilities", "evo", "mirror_target"],
    "SpellState": ["delay_ticks", "travelled", "length", "hits", "level", "form"],
    "BattleState": ["game_over", "winner"],
}


def test_a_declaration_is_read_as_its_types_and_fields():
    assert UNREAD_FIELDS_KEY != UNREAD_FIELDS_BY_KEY
    got = check_unread_fields(LIVE_1218)
    assert got == {k: tuple(v) for k, v in LIVE_1218.items()}
    assert check_unread_fields({}) == {}
    # It travels in a header: through JSON and back it is the same declaration.
    assert check_unread_fields(msgspec.json.decode(msgspec.json.encode(LIVE_1218))) == got


@pytest.mark.parametrize(("declaration", "says"), [
    ({"EntityState": ["stun_tick"]}, "'stun_tick', which EntityState does not have"),
    ({"Entity": ["stun_ticks"]}, "'Entity', which is not one of"),
    ({"EntityExtraState": ["life_ms"]}, "declare its plain fields under EntityState"),
    ({"EntityState": ["life_ms"]}, "a value only the whole export has"),
    ({"PlayerState": ["refill_ms"]}, "a value only the whole export has"),
    ({"BattleState": ["areas"]}, "a value only the whole export has"),
    ({"EntityState": ["buffs", "buffs"]}, "names a field twice"),
    ({"EntityState": "buffs"}, "must be a list of field names"),
    (["EntityState"], "must map row type names to field names"),
])
def test_a_declaration_that_marks_nothing_it_says_is_refused_by_name(declaration, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        check_unread_fields(declaration)


def test_every_not_said_value_is_its_fields_own_default():
    """The table says what an engine without the field sends: the default the row decodes to."""
    assert set(NOT_SAID) <= set(DECLARED_TYPES)
    for name, values in NOT_SAID.items():
        row = DECLARED_TYPES[name]
        defaults = dict(zip(row.__struct_fields__[-len(row.__struct_defaults__):],
                            row.__struct_defaults__, strict=True))
        for field, value in values.items():
            assert field in defaults, (name, field)
            default = defaults[field]
            if isinstance(default, msgspec._core.Factory):
                default = default.factory()
            assert default == value, (name, field, default, value)


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_the_engine_never_sends_a_not_said_value():
    """A played battle, every row read: no field ever holds the value that means "did not say".
    Heroes, champions, evolutions and spells are in it, and the extra unit values are asked for,
    so every column in the table is sent."""
    from royalegym.rust_engine import RustEngine

    eng = RustEngine()
    eng.set_entity_extras(True)
    decks = [["Knight", "ArcherQueen", "Fisherman", "Tesla", "Bowler", "Princess", "Arrows",
              "Graveyard"],
             ["Knight", "Tesla", "IceWizard", "GoblinHut", "MegaKnight", "Zap", "Poison",
              "InfernoDragon"]]
    env = make_env(deck=decks, heroes=["Knight"], evolved=["Tesla"], engine=eng)
    seen = dict.fromkeys(f"{n}.{f}" for n, v in NOT_SAID.items() for f in v)
    counts = dict.fromkeys(seen, 0)
    for seed in (1, 2):
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(300):
            s = eng.state()
            rows = {"EntityState": s.entities, "SpellState": s.spells, "PlayerState": s.players}
            for name, values in NOT_SAID.items():
                for r in rows[name]:
                    for field, value in values.items():
                        assert getattr(r, field) != value, (name, field, r)
                        counts[f"{name}.{field}"] += 1
            acts = {a: int(rng.choice(np.flatnonzero(obs[a]["action_mask"])))
                    for a in env.agents}
            obs, *_ = env.step(acts)
            if not env.agents:
                break
    assert all(counts.values()), {k: v for k, v in counts.items() if not v}
