"""One game client's measured setup through RoyaleGym: ``make_env(client=...)``.

royalesim's ``client_arms(client)`` gives the calibration overrides that run a client's measured
mechanics, as JSON text per key. Which clients there are is royalesim's: 0.1.62 runs the current
client, "16.635" (or a build of it, "16.635.1"), whose arms are {} because the ledger is that
client's, and refuses the older "15.535.29" and "16.402" by name, saying their mechanics were
removed, and any other name, naming the clients it knows. ``rust_engine.client_overrides`` decodes
the arms into ``calibration_overrides`` values, and ``make_env(client=...)`` builds its RustEngine
with them, passing a refusal on. Every client 0.1.62 runs has no arms, so the decoding and the
hand-over are tested with a stand-in client whose arms select the troop arm ``refuse``.

A key in a section this package reads outside the engine (the elixir law, the clock) is refused
as an override, except the two this package does not read, which go to the core alone
(``OVERRIDE_CORE_ONLY``): the order of a tick's phases and when a delayed play's card leaves the
hand.

SKIPS
    The engine tests need the engine. Not a pass without.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import royalegym
from royalegym.action import TileActionParser, mask_disagreements
from royalegym.env import make_env
from royalegym.protocol import BLUE, RED
from royalegym.rust_engine import (
    CORE_IMPORT_ERROR,
    GYM_ARMS,
    OVERRIDE_CORE_ONLY,
    RustEngine,
    client_overrides,
    core_available,
)

CLIENT = "16.635"
#: Clients royalesim 0.1.62 removed.
REMOVED = ("15.535.29", "16.402")


def _needs_engine():
    if not core_available():
        pytest.skip(f"SKIPPED, NOT PASSED: {CORE_IMPORT_ERROR}")
    import royalesim

    return royalesim


def test_the_tick_order_goes_to_the_core_alone_and_nothing_here_reads_it():
    assert frozenset({"match.TICK_ORDER", "match.DELAYED_PLAY_HAND"}) == OVERRIDE_CORE_ONLY
    package = Path(royalegym.__file__).parent
    readers = [p.name for p in package.glob("*.py")
               if "TICK_ORDER" in p.read_text(encoding="utf-8") and p.name != "rust_engine.py"]
    assert readers == [], f"{readers} read match.TICK_ORDER: it is not the core's alone"
    # rust_engine.py names it once, in the allow-list itself; a second mention there is a read.
    engine_text = (package / "rust_engine.py").read_text(encoding="utf-8")
    assert engine_text.count("TICK_ORDER") == 1, "rust_engine.py reads match.TICK_ORDER"
    # match.DELAYED_PLAY_HAND: no module names the key as a string, the way a read would.
    quoted = [p.name for p in package.glob("*.py")
              if '"match.DELAYED_PLAY_HAND"' in p.read_text(encoding="utf-8")
              or '"DELAYED_PLAY_HAND"' in p.read_text(encoding="utf-8")]
    assert quoted == ["rust_engine.py"], quoted


def test_the_current_clients_arms_are_the_ledger_and_the_removed_ones_are_refused():
    royalesim = _needs_engine()
    for name in (CLIENT, f"{CLIENT}.1"):
        raw = royalesim.client_arms(name)
        assert client_overrides(name) == {k: json.loads(v) for k, v in raw.items()} == {}
    for name in REMOVED:
        with pytest.raises(ValueError, match=r"removed.*known clients"):
            client_overrides(name)
    with pytest.raises(ValueError, match="known clients"):
        client_overrides("1.0")


def test_another_match_key_is_still_refused():
    _needs_engine()
    with pytest.raises(ValueError, match=r"match\.MAX_MANA"):
        RustEngine(calibration_overrides={"match.MAX_MANA": 12})


def test_make_env_with_the_current_client_is_the_default_battle():
    """The current client's setup is the ledger, so ``client`` changes nothing: no overrides,
    RoyaleGym's own arms, and the mask agrees with the engine on both seats."""
    _needs_engine()
    env = make_env(client=CLIENT)
    plain = make_env()
    engine = env.engine
    assert engine.calibration_overrides == {} == plain.engine.calibration_overrides
    assert engine.gym_arms == plain.engine.gym_arms == GYM_ARMS
    assert engine.rules() == plain.engine.rules()
    env.reset(seed=3)
    for _ in range(12):
        env.step({"blue": 0, "red": 0})
    parser = TileActionParser()
    parser.bind(engine)
    state = engine.state()
    for team in (BLUE, RED):
        assert mask_disagreements(engine, parser, state, team) == []
    env.close()
    plain.close()


def test_a_clients_arms_are_decoded_and_reach_the_engine_and_the_mask(monkeypatch):
    """A stand-in client with one arm (JSON text, as royalesim gives it): ``client_overrides``
    decodes it, ``make_env`` builds the engine with it in place of RoyaleGym's own arm for that
    key, the mask's rules follow it, and the mask agrees with the engine on both seats."""
    _needs_engine()
    import royalegym.rust_engine as rust_engine

    real = rust_engine._core.client_arms
    arms = {"placement.ILLEGAL_TROOP_TAP": '"refuse"'}
    monkeypatch.setattr(rust_engine._core, "client_arms",
                        lambda name: dict(arms) if name == CLIENT else real(name))
    want = {"placement.ILLEGAL_TROOP_TAP": "refuse"}
    assert client_overrides(CLIENT) == want
    env = make_env(client=CLIENT)
    engine = env.engine
    assert engine.calibration_overrides == want
    assert "placement.ILLEGAL_TROOP_TAP" not in engine.gym_arms, "RoyaleGym's arm won"
    assert engine.rules().illegal_troop_tap == "refuse"
    env.reset(seed=3)
    for _ in range(12):
        env.step({"blue": 0, "red": 0})
    parser = TileActionParser()
    parser.bind(engine)
    state = engine.state()
    for team in (BLUE, RED):
        assert mask_disagreements(engine, parser, state, team) == []
    env.close()


def test_make_env_refuses_a_removed_client():
    _needs_engine()
    for name in REMOVED:
        with pytest.raises(ValueError, match=r"removed.*known clients"):
            make_env(client=name)


def test_a_client_needs_the_rust_engine():
    _needs_engine()
    with pytest.raises(ValueError, match="client"):
        make_env(client=CLIENT, engine="mock")
    with pytest.raises(ValueError, match="known clients"):
        make_env(client="1.0")
