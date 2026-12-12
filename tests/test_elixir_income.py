"""The counted bars take in the elixir the board pays, when asked.

WHY IT EXISTS
    An Elixir Collector pays its side one elixir every 15 s on the 16.635 table (the default
    since royalesim 0.1.65; every 13 s on the 15.535 one) and one more when it dies, and each
    piece of an Elixir Golem pays the OTHER side when it dies. The fair count paid plays and
    presses and regenerated, and took in none of it, so the counted enemy elixir read low by
    every payout while an opponent's Collector stood (the control,
    ``test_without_the_count_a_collector_leaves_the_enemy_count_low``, keeps showing it).
    ``MatchMemory.count_income`` follows each producer from the states as RoyaleSim's
    ``mana_pass`` runs it and pays each death the state shows;
    ``SpatialObsBuilder(elixir_income=True)`` turns it on. Off, nothing changes.

WHAT IT CHECKS
    a. A Collector with its side kept below the cap: both seats' counts equal the engine's two
       bars at every observation, at the env's 10-tick cadence and at every tick, through its
       payouts and its death; without the count the enemy count goes inexact (the control).
    b. Payouts that fall due at the cap are held and paid on release: still exact.
    c. A Zap cast on the Collector at an observation holds its timer: still exact, and with
       economy.STUN_PAUSES_PRODUCTION off (engine and count both) too.
    d. An Elixir Golem's pieces pay the side that kills them: exact.
    e. The builder: ``elixir_income`` is exact through a Collector, says so in ``config()``,
       survives a memory save and load, and is refused by an engine that does not say what
       each unit pays; MockEngine pays nothing and counts nothing. Off, the memory keeps the
       fields it always kept, so a memory saved by an earlier royalegym still loads.
    f. A calibration on an economy arm the count does not follow is refused.
    g. The engine says what each unit pays on the default table (``RustEngine.unit_mana``).
    h. Buffs on a Collector (royalesim 0.1.69's economy.PRODUCTION_SPAWN_SPEED = buffed): a
       Rage, an Ice Wizard's slow, a Snowball, a Freeze and a Zap, alone and overlapping (the
       truncated 91 per cent), at the cap, in double and triple elixir, under each arm of the
       keys the count reads. Both seats' counts equal the engine's bars, and each producer's
       counted timer equals the engine's at least every 10 ticks (the oracle, read from the
       engine's saved state, which no observation shows), so a timer off by a tick fails even
       before a payout moves. A count blind to buffs goes wrong on the same battles (the
       control). At the env's 10, with the observations moved against the shot or the flight
       (``jog``), a slow that lands between two observations is dated from its ms left, and a
       count that takes it to land in the interval's first tick keeps the timer only where it
       did. The engine names each buff's column and times; the dating rule, the arms and the
       saved header are pinned on their own.

SKIPS
    Without royalesim built. Not a pass.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import msgspec
import pytest

from royalegym import rust_engine
from royalegym.action import TileActionParser
from royalegym.mock_engine import MockEngine
from royalegym.obs import IncomeLaw, MatchMemory, SpatialObsBuilder, spawn_speed_pct
from royalegym.protocol import (
    BLUE,
    RED,
    TEAMS,
    BattleState,
    Calibration,
    DeployCommand,
    ElixirLaw,
    MatchSetup,
    ShuffleMode,
    card_is_spell,
    default_calibration,
)
from royalegym.rust_engine import CORE_IMPORT_ERROR, RustEngine, core_available

needs_core = pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))

#: What the 16.635 table (the default from royalesim 0.1.65) pays, as RoyaleSim reports it.
TABLE_16635_MANA = {
    "ElixirCollector": (1000, 15000, 1000, 0),
    "ElixirGolem1": (0, 0, 0, 1000),
    "ElixirGolem2": (0, 0, 0, 500),
    "ElixirGolem4": (0, 0, 0, 500),
}
#: The 15.535 table's (client15535, the default before royalesim 0.1.65): a Collector every 13 s.
TABLE_15535_MANA = {**TABLE_16635_MANA, "ElixirCollector": (1000, 13000, 1000, 0)}
DECK = (
    "Elixir Collector",
    "ElixirGolem",
    "Knight",
    "Skeletons",
    "Minions",
    "Zap",
    "Arrows",
    "Fireball",
)

Script = Callable[[BattleState, dict[str, int], int], list[DeployCommand]]


class Run(NamedTuple):
    memories: list[MatchMemory]
    wrong: list[tuple[int, int, str]]  # every (tick, seat, "enemy"/"own") a count was off
    jumps: list[int]  # payouts each side's bar took in: jumps the regen cannot explain
    held: int  # observations at which Red's memory held a payout of Blue's at the cap
    stunned: int  # observations at which a producer of Blue's showed a stun
    buffed: int  # observations at which a producer of Blue's showed a SpawnSpeed buff
    inexact: int | None  # the first observation at which a memory's ``exact`` was False
    paid: list[int]  # the observations at which Blue's bar took in a payout
    stun_from: int | None  # the first observation at which a producer of Blue's showed a stun
    # Every (tick, seat, uid, counted ms, engine ms) at which a producer's counted payout timer
    # (``record[4]``) was not the engine's (``engine_timers``), checked at least every 10 ticks.
    timers_off: list[tuple[int, int, int, int, int]]
    # Every (tick, name, ms left) at which a buff landed on a producer of Blue's between two
    # observations: one whose kind the observation before did not show, or showed for fewer
    # ticks than have passed (one hung again while it still showed is not listed).
    landed: list[tuple[int, str, int]]
    # Those of ``landed`` whose kind the observation before showed: it ran out in between, and a
    # new one landed.
    again: list[tuple[int, str, int]]
    held_frozen: int  # observations at which a payout of Blue's held at the cap sat under a -100
    mixed: int  # observations at which a producer of Blue's carried a speed-up and a slow at once
    rates: set[int]  # the elixir rates (1, 2, 3) of the observations ``buffed`` counts


def blind(law: IncomeLaw) -> IncomeLaw:
    """``law`` with a timer that ignores buffs (economy.PRODUCTION_SPAWN_SPEED = tick_ms), as
    the count ran before royalesim 0.1.69's buffed arm was followed: the control."""
    return law._replace(spawn_speed=None)


def counting(
    engine: RustEngine, on: bool = True, edit: Callable[[IncomeLaw], IncomeLaw] | None = None
) -> list[MatchMemory]:
    """Both seats' memories, counting the income when ``on``, on the engine's law, or on
    ``edit`` of it."""
    law = ElixirLaw.load()
    mana = engine.unit_mana()
    assert mana is not None, "this engine does not say what each unit pays"
    names = engine.unit_types()
    assert names is not None
    by_type = {names.index(n): row for n, row in mana.items()}
    income = IncomeLaw.load(
        default_calibration(),
        law,
        engine.calibration_overrides,
        engine.buff_spawn_speeds(),
        engine.buff_times(),
    )
    if edit is not None:
        income = edit(income)
    out = []
    for _ in TEAMS:
        m = MatchMemory(len(engine.cards()), law)
        m.bind(engine.cards())
        if on:
            m.count_income(by_type, income)
        out.append(m)
    return out


def engine_timers(engine: RustEngine) -> dict[int, int]:
    """Each standing unit's payout timer, ms, by uid, from the engine's saved state: the
    test's oracle for the count's ``record[4]``, which no observation shows (a unit's uid is
    its side's sequence number twice over plus its team, checked against its position)."""
    ents = json.loads(engine.save_state())["ents"]
    pos = {e.uid: (e.x, e.y) for e in engine.state().entities}
    out = {}
    for i, alive in enumerate(ents["alive"]):
        if not alive:
            continue
        team = BLUE if ents["team"][i] == "Blue" else RED
        uid = 2 * ents["team_seq"][i] + team
        if uid in pos:
            at = ents["pos"][i]
            assert (at["x"], at["y"]) == pos[uid], f"uid {uid} is not the saved unit {i}"
            out[uid] = ents["mana_ms"][i]
    return out


def play_out(
    engine: RustEngine,
    script: Script,
    ticks: int,
    every: int = 10,
    on: bool = True,
    decks: tuple[Sequence[str], Sequence[str]] = (DECK, DECK),
    edit: Callable[[IncomeLaw], IncomeLaw] | None = None,
    jog: tuple[str, int] | None = None,
    start_tick: int | None = None,
    elixir: list[int] | None = None,
):
    """Run ``script`` (commands only at observations, as the env sends them) for ``ticks``,
    observing every ``every`` ticks with both seats' memories (``Run``). ``jog`` (card, n):
    the step that plays that card is ``n`` ticks instead (0: ``every``), which moves the
    observations after it against what the card does next (a shot's walk and flight, a
    spell's flight, a fuse). ``start_tick`` and ``elixir``: the clock and both bars the match
    starts at (the deploy lockout's end, and the rules', when None)."""
    ids = {c.name: c.card_id for c in engine.cards()}
    engine.reset(
        5,
        MatchSetup(
            decks=[[ids[n] for n in deck] for deck in decks],
            shuffle=ShuffleMode.NONE,
            start_tick=engine.rules().deploy_lockout_ticks if start_tick is None else start_tick,
            elixir_milli=elixir,
        ),
    )
    mem = counting(engine, on, edit)
    s = engine.state()
    for team in TEAMS:
        mem[team].seed(s, team)
    wrong: list[tuple[int, int, str]] = []
    jumps = [0, 0]
    held = stunned = buffed = held_frozen = mixed = 0
    rates: set[int] = set()
    inexact = stun_from = None
    paid: list[int] = []
    timers_off: list[tuple[int, int, int, int, int]] = []
    landed: list[tuple[int, str, int]] = []
    again: list[tuple[int, str, int]] = []
    shown: dict[int, list[tuple[str, int]]] = {}
    checked = -10
    paying = set(engine.unit_mana() or ())
    names = engine.unit_types() or []
    column = engine.buff_spawn_speeds() or {}
    end = s.tick + ticks
    while s.tick + every <= end:
        if s.game_over:
            break
        cmds = script(s, ids, engine.arena().subtile)
        spent = [0, 0]
        for c in cmds:
            spent[c.team] += 1000 * engine.cards()[s.players[c.team].hand[c.hand_slot]].elixir
        before = [s.players[t].elixir_milli for t in TEAMS]
        n = every
        if jog is not None and any(
            engine.cards()[s.players[c.team].hand[c.hand_slot]].name == jog[0] for c in cmds
        ):
            n, jog = jog[1] or every, None
        engine.step(cmds, n)
        dt, last = s.tick_ms, s.tick
        s = engine.state()
        for t in TEAMS:
            # A bar never gains more than the regen of ``every`` ticks at 3x without a payout.
            if s.players[t].elixir_milli - before[t] + spent[t] > n * 60:
                jumps[t] += 1
                if t == BLUE:
                    paid.append(s.tick)
        for team in TEAMS:
            m = mem[team]
            m.observe(s, team)
            if m.enemy_elixir_milli() != s.players[1 - team].elixir_milli:
                wrong.append((s.tick, team, "enemy"))
            if m.own_elixir_milli() != s.players[team].elixir_milli:
                wrong.append((s.tick, team, "own"))
            if not m.exact and inexact is None:
                inexact = s.tick
        if on and s.tick - checked >= 10 and any(m.producers for m in mem):
            checked = s.tick
            timer = engine_timers(engine)
            ready = {e.uid for e in s.entities if e.deploy_ticks == 0}
            for team in TEAMS:
                for r in mem[team].producers:
                    if r[0] in ready and r[3] < s.tick:
                        assert r[0] in timer, f"no saved timer for unit {r[0]}"
                        if r[4] != timer[r[0]]:
                            timers_off.append((s.tick, team, r[0], r[4], timer[r[0]]))
        mine = [
            e
            for e in s.entities
            if e.team == BLUE and e.unit_type >= 0 and names[e.unit_type] in paying
        ]
        for e in mine:
            then = [(name, ms - dt * (s.tick - last)) for name, ms in shown.get(e.uid, [])]
            lasting = {name for name, ms in then if ms > 0}
            for name, ms in e.buffs:
                if (name, ms) in then:
                    then.remove((name, ms))
                elif name not in lasting:
                    landed.append((s.tick, name, ms))
                    if any(name == was for was, _ in then):
                        again.append((s.tick, name, ms))
            shown[e.uid] = list(e.buffs)
        if on:
            held += any(r[1] == BLUE and r[4] == 0 for r in mem[RED].producers)
            frozen = {e.uid for e in mine if any(column.get(name) == -100 for name, _ in e.buffs)}
            held_frozen += any(
                r[1] == BLUE and r[4] == 0 and r[0] in frozen for r in mem[RED].producers
            )
        stun = any(
            e.team == BLUE and e.stun_ticks > 0 and names[e.unit_type] in paying
            for e in s.entities
            if e.unit_type >= 0
        )
        stunned += stun
        if stun and stun_from is None:
            stun_from = s.tick
        moving = [[column.get(name) or 0 for name, _ in e.buffs] for e in mine]
        if any(any(moving_one) for moving_one in moving):
            buffed += 1
            rates.add(s.elixir_rate)
        mixed += any(
            any(c > 0 for c in cs) and any(-100 < c < 0 for c in cs) for cs in moving
        )
    assert jog is None or s.game_over, f"no step played {jog[0]}: the observations never moved"
    return Run(
        mem, wrong, jumps, held, stunned, buffed, inexact, paid, stun_from, timers_off, landed,
        again, held_frozen, mixed, rates,
    )


#: Where each side spends without touching the scene: a spell on empty ground in the other
#: half, clear of the towers and of the Collector, or a troop in its own back corner (tiles).
EMPTY = {BLUE: (1, 22), RED: (16, 9)}
BACK = {BLUE: (2, 2), RED: (15, 29)}


def spend(team: int, player, cards, t: int, keep=(), empty=EMPTY, back=BACK) -> list[DeployCommand]:
    """One play of the cheapest card in ``team``'s hand but ``keep``, a spell first, on
    ``empty`` ground or, a troop, at the ``back`` (tiles by side)."""
    live = [c for c in player.hand if c >= 0 and c not in keep]
    if not live:
        return []
    spells = [c for c in live if card_is_spell(cards[c])]
    pick = min(spells or live, key=lambda c: cards[c].elixir)
    if player.elixir_milli < 1000 * cards[pick].elixir:
        return []
    x, y = empty[team] if pick in spells else back[team]
    return [DeployCommand(team, player.hand.index(pick), x * t + t // 2, y * t + t // 2)]


def collector_script(spend_after: int | None = 0, zap_after: int | None = None) -> Script:
    """Blue cycles to the Collector and plays it; then, from ``spend_after`` ticks after the
    play (None: never), spends whenever it nears the cap. With ``zap_after``, Red cycles to its
    Zap and casts it on the Collector that many ticks after the Collector's play. Red spends
    whenever it nears the cap. Neither side plays a Collector or an Elixir Golem but Blue's
    one Collector."""
    state = {"at": None, "zapped": False}

    def script(s: BattleState, ids: dict[str, int], t: int) -> list[DeployCommand]:
        cards = ENGINE_CARDS[0]
        blue, red = s.players[BLUE], s.players[RED]
        coll, golem, zap = ids["Elixir Collector"], ids["ElixirGolem"], ids["Zap"]
        spot = (9 * t + t // 2, 8 * t + t // 2)
        cmds: list[DeployCommand] = []
        if state["at"] is None:
            if coll not in blue.hand:
                cmds += spend(BLUE, blue, cards, t, keep=(coll, golem))
            elif blue.elixir_milli >= 1000 * cards[coll].elixir:
                cmds.append(DeployCommand(BLUE, blue.hand.index(coll), *spot))
                state["at"] = s.tick
        elif (
            spend_after is not None
            and s.tick >= state["at"] + spend_after
            and blue.elixir_milli >= 8500
        ):
            cmds += spend(BLUE, blue, cards, t, keep=(coll, golem))
        wants_zap = zap_after is not None and not state["zapped"]
        if wants_zap and zap in red.hand:
            ready = state["at"] is not None and s.tick >= state["at"] + zap_after
            if ready and red.elixir_milli >= 1000 * cards[zap].elixir:
                cmds.append(DeployCommand(RED, red.hand.index(zap), *spot))
                state["zapped"] = True
        elif wants_zap or red.elixir_milli >= 8500:
            cmds += spend(
                RED, red, cards, t, keep=(coll, golem, zap) if wants_zap else (coll, golem)
            )
        return cmds

    return script


#: The catalogue the scripts read, set by ``engine()`` (scripts get the state and ids only).
ENGINE_CARDS: list = [None]


def parser_for(e) -> TileActionParser:
    parser = TileActionParser()
    parser.bind(e)
    return parser


def engine(**kw) -> RustEngine:
    e = RustEngine(**kw)
    ENGINE_CARDS[0] = e.cards()
    return e


@needs_core
@pytest.mark.parametrize("every", [10, 1])
def test_a_collector_kept_below_the_cap_is_counted_exactly(every: int) -> None:
    e = engine()
    run = play_out(e, collector_script(), 2700, every)
    assert run.jumps[BLUE] >= 6, (
        f"the Collector paid {run.jumps[BLUE]} times: the scenario lost its point"
    )
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


@needs_core
@pytest.mark.parametrize(("table", "period"), [("client15535", 13000),
                                               ("client160635007_20261103", 15000)])
def test_a_collector_on_either_table_is_counted_exactly(table: str, period: int) -> None:
    """The 16.635 table pays every 15 s, the 15.535 one every 13 s: the period is the
    engine's, read through ``unit_mana``, not a constant here."""
    e = engine(calibration_overrides={"cards.CARD_TABLE": table})
    assert e.unit_mana()["ElixirCollector"][1] == period
    run = play_out(e, collector_script(), 2700, 1)
    assert run.jumps[BLUE] >= 5, f"the Collector paid {run.jumps[BLUE]} times"
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


@needs_core
def test_without_the_count_a_collector_leaves_the_enemy_count_low() -> None:
    run = play_out(engine(), collector_script(), 1500, on=False)
    assert run.jumps[BLUE] >= 3
    # Only the enemy count shows it: the own bar is visible and resynced every observation.
    assert any(team == RED and what == "enemy" for _, team, what in run.wrong), run.wrong[:5]


@needs_core
def test_payouts_due_at_the_cap_are_held_and_counted() -> None:
    e = engine()
    # Blue sits at the cap for 900 ticks after its Collector lands, then spends.
    run = play_out(e, collector_script(spend_after=900), 2000)
    assert run.held >= 3, f"a payout was held at {run.held} observations"
    assert run.jumps[BLUE] >= 2, "no payout after the release"
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


@needs_core
@pytest.mark.parametrize(
    ("pauses", "arm"), [(True, None), (False, "tick_ms"), (False, "buffed")]
)
def test_a_zap_on_the_collector_holds_its_timer_and_the_count_follows(
    pauses: bool, arm: str | None
) -> None:
    """A Zap stuns the Collector; with economy.STUN_PAUSES_PRODUCTION its payout timer holds
    through the stun, without it the timer runs on, and either way the count follows, payout and
    timer. From royalesim 0.1.69 the Zap's row also holds the timer under
    economy.PRODUCTION_SPAWN_SPEED = buffed (it carries SpawnSpeed -100), so the running-timer
    case runs both of that key's arms where the ledger has the key (``arm``; None: the ledger's
    own). Where it does not, the timer ignores buffs, which is tick_ms, and buffed is skipped."""
    overrides: dict[str, object] = {}
    if not pauses:
        overrides["economy.STUN_PAUSES_PRODUCTION"] = False
    if arm is not None:
        if "PRODUCTION_SPAWN_SPEED" in default_calibration().raw.get("economy", {}):
            overrides["economy.PRODUCTION_SPAWN_SPEED"] = arm
        elif arm != "tick_ms":
            pytest.skip(f"SKIPPED, NOT PASSED: this ledger has no {arm} arm (royalesim < 0.1.69)")
    e = engine(**({"calibration_overrides": overrides} if overrides else {}))
    run = play_out(e, collector_script(zap_after=100), 1500)
    assert run.stunned >= 1, "the Zap never stunned the Collector"
    assert run.jumps[BLUE] >= 2
    assert not run.wrong, run.wrong[:5]
    assert not run.timers_off, run.timers_off[:5]
    assert all(m.exact for m in run.memories)
    if arm == "buffed":
        # The Zap's row holds the timer here and tick_ms does not: the arm is its own case.
        tick_ms = {**overrides, "economy.PRODUCTION_SPAWN_SPEED": "tick_ms"}
        e = engine(calibration_overrides=tick_ms)
        other = play_out(e, collector_script(zap_after=100), 1500)
        assert run.paid != other.paid, "the Zap's row moved no payout: the arm lost its point"


@needs_core
def test_a_zap_on_the_tick_a_payout_falls_due_holds_it_from_the_next_tick() -> None:
    """A Zap cast at the very observation on whose tick Blue's Collector pays: the engine pays
    in that tick's Move, before the Zap lands in its Resolve, and holds the timer from the next
    tick. Observed every tick, a count that held it from the cast tick pays ten ticks late."""
    first = play_out(engine(), collector_script(), 1500, 1)
    assert first.paid, "the Collector never paid"
    due = first.paid[0] - 1  # the tick it paid on, which the next state shows
    at = engine_play_tick(collector_script())
    run = play_out(engine(), collector_script(zap_after=due - at), 1500, 1)
    assert run.stun_from == due + 1, f"the Zap landed at {run.stun_from}, not on {due}"
    assert run.paid[0] == first.paid[0], "the payout moved: the Zap was not cast on its tick"
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


def engine_play_tick(script: Script) -> int:
    """The tick at which ``script`` plays Blue's Collector, observed every tick."""
    e = engine()
    ids = {c.name: c.card_id for c in e.cards()}
    e.reset(
        5,
        MatchSetup(
            decks=[[ids[n] for n in DECK]] * 2,
            shuffle=ShuffleMode.NONE,
            start_tick=e.rules().deploy_lockout_ticks,
        ),
    )
    coll = ids["Elixir Collector"]
    for _ in range(1500):
        s = e.state()
        cmds = script(s, ids, e.arena().subtile)
        if any(c.team == BLUE and s.players[BLUE].hand[c.hand_slot] == coll for c in cmds):
            return s.tick
        e.step(cmds, 1)
    raise AssertionError("Blue never played its Collector")


def golem_script() -> Script:
    """Blue plays its Elixir Golem at the left bridge, and Red's towers take it apart; both
    sides spend whenever they near the cap, so no payout meets it."""
    state = {"at": None}

    def script(s: BattleState, ids: dict[str, int], t: int) -> list[DeployCommand]:
        cards = ENGINE_CARDS[0]
        blue, red = s.players[BLUE], s.players[RED]
        coll, golem = ids["Elixir Collector"], ids["ElixirGolem"]
        cmds: list[DeployCommand] = []
        if state["at"] is None:
            if golem not in blue.hand:
                cmds += spend(BLUE, blue, cards, t, keep=(coll, golem))
            elif blue.elixir_milli >= 1000 * cards[golem].elixir:
                cmds.append(
                    DeployCommand(BLUE, blue.hand.index(golem), 3 * t + t // 2, 13 * t + t // 2)
                )
                state["at"] = s.tick
        elif blue.elixir_milli >= 8500:
            cmds += spend(BLUE, blue, cards, t, keep=(coll, golem))
        if red.elixir_milli >= 7000:
            cmds += spend(RED, red, cards, t, keep=(coll, golem))
        return cmds

    return script


@needs_core
def test_an_elixir_golems_pieces_pay_the_side_that_kills_them() -> None:
    run = play_out(engine(), golem_script(), 1500)
    assert run.jumps[RED] >= 3, f"Red's bar took in {run.jumps[RED]} death payouts"
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


# -- buffs on a producer (royalesim 0.1.69, economy.PRODUCTION_SPAWN_SPEED) ----------------

#: The decks of the buff scenes: Blue's holds its Collector and a Rage, Red's what slows it.
OWN_DECK = (
    "Elixir Collector", "Rage", "Knight", "Skeletons", "Minions", "Zap", "Arrows", "Fireball"
)
FOE_DECK = ("IceWizard", "Snowball", "Freeze", "Zap", "Knight", "Skeletons", "Minions", "Arrows")
#: Where Blue's Collector stands (tiles): before its left crown tower, where a Red Ice Wizard put
#: down at the left bridge comes to shoot it.
LANE = (3, 12)
LEFT_BRIDGE = (3, 17)
#: Where each side spends, away from that lane: spells on the far side, troops at the right back.
FAR = {BLUE: (16, 22), RED: (16, 9)}
RIGHT_BACK = {BLUE: (15, 2), RED: (15, 29)}


def buff_script(casts: Sequence[tuple[int, str, int]], hold: bool = False) -> Script:
    """Blue cycles to its Collector and plays it at LANE; then each of ``casts`` (side, card,
    ticks after the Collector's play), in order for each side, goes down once it is due and its
    side holds the card and the elixir: an Ice Wizard at LEFT_BRIDGE, any other card on the
    Collector, and "spend" one play of the side's cheapest card away from the lane. A side
    cycles to a due cast with its other cards, and otherwise spends whenever it nears the cap,
    away from the lane, keeping the cards still to come; with ``hold`` Blue does not, so it sits
    at the cap and a payout due there waits for its next cast."""
    state: dict = {"at": None, "done": [0, 0]}
    plan = [[c for c in casts if c[0] == side] for side in TEAMS]

    def script(s: BattleState, ids: dict[str, int], t: int) -> list[DeployCommand]:
        cards = ENGINE_CARDS[0]
        coll = ids["Elixir Collector"]

        def tile(x: int, y: int) -> tuple[int, int]:
            return x * t + t // 2, y * t + t // 2

        cmds: list[DeployCommand] = []
        for side in TEAMS:
            p = s.players[side]
            todo = plan[side][state["done"][side] :]
            keep = {ids[name] for _, name, _ in todo if name in ids} | {coll}
            if side == BLUE and state["at"] is None:
                if coll not in p.hand:
                    cmds += spend(BLUE, p, cards, t, keep, FAR, RIGHT_BACK)
                elif p.elixir_milli >= 1000 * cards[coll].elixir:
                    cmds.append(DeployCommand(BLUE, p.hand.index(coll), *tile(*LANE)))
                    state["at"] = s.tick
                continue
            if todo and state["at"] is not None and s.tick >= state["at"] + todo[0][2]:
                if todo[0][1] == "spend":
                    got = spend(side, p, cards, t, keep, FAR, RIGHT_BACK)
                    cmds += got
                    state["done"][side] += bool(got)
                    continue
                card = ids[todo[0][1]]
                if card not in p.hand:
                    cmds += spend(side, p, cards, t, keep, FAR, RIGHT_BACK)
                elif p.elixir_milli >= 1000 * cards[card].elixir:
                    where = LEFT_BRIDGE if todo[0][1] == "IceWizard" else LANE
                    cmds.append(DeployCommand(side, p.hand.index(card), *tile(*where)))
                    state["done"][side] += 1
            elif p.elixir_milli >= 8500 and not (hold and side == BLUE):
                cmds += spend(side, p, cards, t, keep, FAR, RIGHT_BACK)
        return cmds

    return script


def runs_buffed(e: RustEngine) -> bool:
    """Whether ``e`` runs a producer's timer at its buffs (economy.PRODUCTION_SPAWN_SPEED =
    buffed, royalesim 0.1.69 on; a ledger without the key runs tick_ms)."""
    law = IncomeLaw.load(default_calibration(), ElixirLaw.load(), e.calibration_overrides)
    return law.spawn_speed is not None


def counted_exactly_with_its_point(
    kw: dict,
    casts: Sequence[tuple[int, str, int]],
    ticks: int,
    every: int,
    hold: bool = False,
    control: bool = True,
    **play: Any,
) -> Run:
    """``buff_script(casts, hold)`` played out: both seats' counts equal the engine's bars at
    every observation, each producer's counted timer equals the engine's (``timers_off``),
    and both stay exact. Under the buffed arm a count blind to buffs goes wrong on the same
    battle (the control, unless ``control`` is False), or the scene would pass without the
    buffs followed."""
    def go(edit: Callable[[IncomeLaw], IncomeLaw] | None = None) -> Run:
        return play_out(
            engine(**kw), buff_script(casts, hold), ticks, every,
            decks=(OWN_DECK, FOE_DECK), edit=edit, **play,
        )

    run = go()
    assert not run.wrong, run.wrong[:5]
    assert not run.timers_off, run.timers_off[:5]
    assert all(m.exact for m in run.memories)
    if control and runs_buffed(engine(**kw)):
        assert any(team == RED and what == "enemy" for _, team, what in go(blind).wrong), (
            "a count blind to the buffs stayed right: the scene lost its point"
        )
    return run


def undated(law: IncomeLaw) -> IncomeLaw:
    """``law`` without the times the buffs are hung for: every buff that lands between two
    observations is taken to land in the interval's first tick (the control of the dating)."""
    return law._replace(buff_times=())


def slow_landings(run: Run, every: int) -> tuple[list[int], list[int]]:
    """The ms left at which each Ice Wizard slow a producer of Blue's showed first: (those that
    landed in an interval's first tick, the rest). A slow hung for ``t`` ms that lands in the
    first tick of an ``every``-tick interval shows ``t`` less ``every - 1`` ticks."""
    first, later = [], []
    for _, name, ms in run.landed:
        if "IceWizardSlowDown" in name.split("|"):
            on_first = ms in (t - (every - 1) * 50 for t in (2500, 3000))
            (first if on_first else later).append(ms)
    return first, later


@needs_core
@pytest.mark.parametrize(
    ("every", "expiry"),
    [(1, "ceil_from_next_tick"), (10, "ceil_from_next_tick"), (1, "one_tick_short")],
)
def test_a_collector_raged_by_its_own_side_is_counted_exactly(every: int, expiry: str) -> None:
    """Blue's Rage on its own Collector: under the buffed arm its timer steps 65 ms a tick
    while the Rage holds, and the next payout comes some 30 ticks early. Both seats count it,
    payout and timer, at every tick and at the env's 10, and with either countdown of buffs. A
    Rage is not dated from its ms left: its area hangs it again every 300 ms, so that dates
    only the last hit. It is taken to land in an interval's first tick, which at the env's 10
    is where a Rage spell cast at an observation lands, so the timer holds there too."""
    kw = {"calibration_overrides": {"status.BUFF_EXPIRY_TICK_ALIGNMENT": expiry}}
    run = counted_exactly_with_its_point(kw, [(BLUE, "Rage", 150)], 1200, every)
    assert run.buffed * every >= 60, f"the Rage sat on the Collector {run.buffed} observations"
    assert run.jumps[BLUE] >= 3, f"the Collector paid {run.jumps[BLUE]} times"


@needs_core
def test_a_collector_raged_then_frozen_and_zapped_at_the_envs_cadence() -> None:
    """Blue's Rage, then Red's Freeze and Zap on Blue's Collector, observed every 10 ticks: the
    Rage lands in an interval's first tick and the hold on the Freeze's cast, and both seats
    follow the timer through all three."""
    casts = [(BLUE, "Rage", 170), (RED, "Freeze", 210), (RED, "Zap", 310)]
    run = counted_exactly_with_its_point({}, casts, 1000, 10)
    assert run.buffed >= 10, f"a buff sat on the Collector {run.buffed} observations"
    assert run.jumps[BLUE] >= 2, f"the Collector paid {run.jumps[BLUE]} times"


@needs_core
def test_a_collector_slowed_by_an_enemy_ice_wizard_is_counted_exactly() -> None:
    """Red's Ice Wizard shoots Blue's Collector, each shot slowing its timer to 35 ms a tick for
    2.5 s, until it falls: its payout comes some 60 ticks late, and then its death pays. Observed
    every tick, each slow shows on the tick after it lands."""
    run = counted_exactly_with_its_point({}, [(RED, "IceWizard", 150)], 1000, 1)
    assert run.buffed >= 200, f"the slow sat on the Collector {run.buffed} observations"
    assert run.jumps[BLUE] >= 2, f"the Collector paid {run.jumps[BLUE]} times"


@needs_core
@pytest.mark.parametrize("jog", range(10))
def test_an_ice_wizard_shot_landing_between_observations_is_dated_from_its_ms_left(
    jog: int,
) -> None:
    """At the env's 10 an Ice Wizard's first shot lands on any tick of an interval: the step
    that plays it is ``jog`` ticks (10 for 0), which moves the observations against it, one
    tick of the ten per case. The slow is dated from its ms left and the 2500 ms the card
    table hangs it for, so the count's timer is the engine's at every observation, and on
    through the shots that hang it again. The control, which takes it to land in the
    interval's first tick, keeps the timer exactly where it did land there and runs off it
    everywhere else."""
    casts = [(RED, "IceWizard", 150)]
    run = counted_exactly_with_its_point(
        {}, casts, 1000, 10, control=False, jog=("IceWizard", jog)
    )
    first, later = slow_landings(run, 10)
    assert first + later, "no slow landed on the Collector"
    assert run.buffed >= 20, f"the slow sat on the Collector {run.buffed} observations"
    if runs_buffed(engine()):
        control = play_out(
            engine(), buff_script(casts), 1000, 10, decks=(OWN_DECK, FOE_DECK), edit=undated,
            jog=("IceWizard", jog),
        )
        assert bool(control.timers_off) == bool(later), (later, control.timers_off[:3])


@needs_core
@pytest.mark.parametrize("jog", range(10))
def test_a_snowball_landing_between_observations_is_dated_from_its_ms_left(jog: int) -> None:
    """A Snowball flies some ticks before it lands, so at the env's 10 its slow lands on any
    tick of an interval (the step that casts it is ``jog`` ticks, 10 for 0: one tick of the
    ten per case). Dated from its ms left and its 3000 ms, the count's timer is the engine's
    at every observation. The control, which takes it to land in the interval's first tick,
    keeps the timer exactly where it did land there and runs off it everywhere else."""
    casts = [(RED, "Snowball", 120)]
    run = counted_exactly_with_its_point(
        {}, casts, 700, 10, control=False, jog=("Snowball", jog)
    )
    first, later = slow_landings(run, 10)
    assert len(first + later) == 1, f"the Snowball's slow showed {first + later}"
    if runs_buffed(engine()):
        control = play_out(
            engine(), buff_script(casts), 700, 10, decks=(OWN_DECK, FOE_DECK), edit=undated,
            jog=("Snowball", jog),
        )
        assert bool(control.timers_off) == bool(later), (later, control.timers_off[:3])


@needs_core
def test_a_slow_that_runs_out_and_one_that_lands_in_one_interval_are_two_buffs() -> None:
    """Red's Snowball slows Blue's Collector for 3000 ms; it runs out, and an Ice Wizard's first
    shot slows it again, inside one interval of the env's 10. The state shows one slow of the
    same kind both times, but its ms left is not the first counted down: the first ran out and
    the second landed, dated from its own ms left, and the count's timer is the engine's at
    every observation. Matched by name alone, the second would be taken for the first."""
    casts = [(RED, "Snowball", 120), (RED, "IceWizard", 164)]
    run = counted_exactly_with_its_point({}, casts, 700, 10, control=False)
    assert run.again, f"no slow ran out and landed again in one interval: {run.landed}"


@needs_core
def test_a_raged_and_slowed_collector_steps_the_truncated_91_per_cent() -> None:
    """A Rage and an Ice Wizard's slow on one Collector at once: 130 times 70, truncated, is
    91, a 45 ms step (45.5 untruncated). Every other step a buff gives is a whole number of ms,
    so this is the scene where the truncation shows: both seats' timers are the engine's at
    every tick."""
    casts = [(RED, "IceWizard", 100), (BLUE, "Rage", 130), (RED, "IceWizard", 400),
             (BLUE, "Rage", 440)]
    run = counted_exactly_with_its_point({}, casts, 1100, 1)
    assert run.mixed >= 60, f"the Rage and the slow overlapped {run.mixed} ticks"


@needs_core
def test_a_payout_held_at_the_cap_is_paid_on_release_under_a_freeze() -> None:
    """Blue sits at the cap, so its Collector's payout falls due and waits, its timer at 0. Red
    freezes it, and Blue spends while the Freeze's -100 row holds the timer. With
    economy.STUN_PAUSES_PRODUCTION off the row alone holds it, and the engine still pays the
    held payout on the tick Blue drops below the cap: a step of 0 from a timer at 0 is due.
    Both seats count it: a count that held the payout through the row would pay it late, and
    its bars would disagree from the release on. (A count blind to buffs is no control here: at
    the cap it holds the payout too, and Blue is back at the cap before its next one.)"""
    kw = {"calibration_overrides": {"economy.STUN_PAUSES_PRODUCTION": False}}
    casts = [(RED, "Freeze", 626), (BLUE, "spend", 643)]
    run = counted_exactly_with_its_point(kw, casts, 1100, 1, hold=True, control=False)
    assert run.held_frozen >= 10, f"a held payout sat under the Freeze {run.held_frozen} ticks"
    release = next(t for t in run.paid if t > 643)
    frozen_until = max(t for t, name, _ in run.landed if "Freeze" in name.split("|")) + 60
    assert release < frozen_until, f"the payout came at {release}, after the Freeze"


@needs_core
@pytest.mark.parametrize("rate", ["fixed_interval", "scaled_with_elixir_rate"])
def test_buffs_on_a_collector_in_double_and_triple_elixir(rate: str) -> None:
    """Late in the match, in double elixir and on into triple: Blue's Rage and Red's Ice
    Wizard on Blue's Collector, under either economy.PRODUCTION_RATE_IN_DOUBLE_ELIXIR. Under
    scaled_with_elixir_rate the timer's step is the regen's, 100 ms, and the buffs take their
    per cent of that: 130 under the Rage, 70 under the slow."""
    kw = {"calibration_overrides": {"economy.PRODUCTION_RATE_IN_DOUBLE_ELIXIR": rate}}
    casts = [(BLUE, "Rage", 40), (RED, "IceWizard", 60), (BLUE, "Rage", 300)]
    run = counted_exactly_with_its_point(
        kw, casts, 700, 1, start_tick=4700, elixir=[10000, 10000]
    )
    assert run.rates >= {2, 3}, f"the buffs sat on the Collector at rates {run.rates}"
    assert run.jumps[BLUE] >= 2, f"the Collector paid {run.jumps[BLUE]} times"


@needs_core
@pytest.mark.parametrize(
    ("pauses", "expiry"),
    [(True, "ceil_from_next_tick"), (False, "ceil_from_next_tick"), (True, "one_tick_short")],
)
def test_a_collector_snowballed_and_frozen_is_counted_exactly(pauses: bool, expiry: str) -> None:
    """Red's Snowball (a 3 s slow, landing a flight after its cast) and Freeze (a hold, and a
    -100 row) on Blue's Collector. With economy.STUN_PAUSES_PRODUCTION off the Freeze holds the
    timer through its -100 row alone, under the buffed arm; the count follows either way, and
    with either countdown of holds and buffs (one_tick_short: a tick of each is gone by the
    payout)."""
    kw = {
        "calibration_overrides": {
            "economy.STUN_PAUSES_PRODUCTION": pauses,
            "status.BUFF_EXPIRY_TICK_ALIGNMENT": expiry,
        }
    }
    casts = [(RED, "Snowball", 120), (RED, "Freeze", 420)]
    run = counted_exactly_with_its_point(kw, casts, 1500, 1)
    assert run.buffed >= 120, f"a buff sat on the Collector {run.buffed} observations"
    assert run.stunned >= 60 or not pauses, f"the Freeze held it {run.stunned} observations"
    assert run.jumps[BLUE] >= 3, f"the Collector paid {run.jumps[BLUE]} times"


def test_a_buff_landing_between_observations_is_dated_where_one_time_fits() -> None:
    """``MatchMemory._landed``: the first tick of an interval a buff first seen at its end acts
    on. Dated from its ms left where just one time the table hangs it for, hung once, puts the
    landing in the interval; otherwise the interval's second tick (index 1)."""
    m = MatchMemory(1, ElixirLaw.load())
    slow = ((1000, False), (2500, True), (3000, True))
    assert m._landed(slow, 2300, 10) == 6  # 4 ticks of its 2500 gone: it acts on the last 4
    assert m._landed(slow, 2050, 10) == 1  # landed in the interval's first tick
    assert m._landed(slow, 2500, 10) == 10  # landed in its last tick: it acts from the next
    assert m._landed(slow, 2550, 10) == 1  # 3000's, in the first tick
    assert m._landed(slow, 2300, 20) == 1  # 2500 and 3000 both fit: undated
    assert m._landed(slow, 850, 10) == 1  # 1000 fits, and an area may hang it again: undated
    assert m._landed(slow, 2510, 10) == 1  # no time fits: undated
    assert m._landed(((2500, True),), 2330, 10) == 1  # 170 ms is no whole number of ticks
    assert m._landed(slow, 2300, 1) == 1  # observed every tick it acts from the next one
    assert m._landed((), 2300, 10) == 1  # an engine that cannot say its times


@needs_core
def test_the_engine_names_the_times_each_buff_is_hung_for() -> None:
    """``RustEngine.buff_times``: the Ice Wizard's shot hangs its slow 2500 ms and the
    Snowball 3000, each once; a Rage's area hangs it 1000 ms again every 300, so its time is not
    once; a Freeze 3500 ms once. By the kind's name, as ``buff_spawn_speeds``."""
    e = engine()
    times = e.buff_times()
    assert times is not None
    assert set(times) == set(e.buff_kinds() or ())

    def of(row: str) -> dict[int, bool]:
        return times[next(k for k in times if row in k.split("|"))]

    assert of("IceWizardSlowDown")[2500] is True
    assert of("IceWizardSlowDown")[3000] is True
    assert of("Rage"), "no time for a Rage"
    assert not any(of("Rage").values()), of("Rage")
    assert of("Freeze")[3500] is True


def test_the_buff_times_are_read_where_the_table_hangs_each_buff() -> None:
    """The table reading behind ``RustEngine.buff_times``, on a table made up for it: a hit's
    ``target_buff`` or an area's ``buff`` with a ``buff_time_ms`` gives that time, once unless
    the area hangs it again (a HitSpeed, even of 0, or an offset, a cap to its life, a
    ControlsBuff); any other record that names the buff gives every ms value it holds, never
    once. A time is once only where every record giving it is, in whichever order they are
    read; a name given two columns has none."""
    def row(name: str, column: int) -> dict[str, Any]:
        return {"name": name, "spawn_speed_multiplier_raw": column}

    table = {
        "buffs": {"Slow": {**row("Slow", -30), "hit_frequency_ms": 700}},
        "projectiles": {
            "Shot": {"target_buff": row("Slow", -30), "buff_time_ms": 2500, "speed": 700},
            "Ball": {"target_buff": row("Slow", -30), "buff_time_ms": 3000},
        },
        "area_effect_objects": {
            "Pulse": {"buff": row("Slow", -30), "buff_time_ms": 1000, "hit_speed_ms": 300},
            "Twice": {"buff": row("Haste", 130), "buff_time_ms": 4000, "hit_speed_ms": 0},
            "Capped": {"buff": row("Haste", 130), "buff_time_ms": 900,
                       "cap_buff_time_to_area_effect_time": True},
            "Plain": {"buff": row("Haste", 130), "buff_time_ms": 500,
                      "cap_buff_time_to_area_effect_time": False},
            "Odd": {"buff": row("Odd", -100)},
        },
        "units": {
            "Hero": {"on_hit": {"buff": row("Slow", -30), "time_ms": 2000, "delay_ms": 0}},
            "Twin": {"buff": row("Odd", 50), "buff_time_ms": 100},
            # One time from a record that hangs it once and one that hangs it again, read in
            # each order: neither makes it once.
            "Lobber": {"target_buff": row("Slow", -30), "buff_time_ms": 4000},
            "Stomper": {"buff": row("Slow", -30), "buff_time_ms": 4500, "hit_speed_ms": 500},
            # One time hung once and also named by another record, in each order.
            "Thrower": {"target_buff": row("Slow", -30), "buff_time_ms": 6500},
            "Aura": {"aura": {"buff": row("Slow", -30), "linger_ms": 6000}},
        },
        "spells": {
            "Puddle": {"buff": row("Slow", -30), "buff_time_ms": 4000, "hit_speed_ms": 500},
            "Splash": {"target_buff": row("Slow", -30), "buff_time_ms": 4500},
            "Mist": {"buff": row("Slow", -30), "linger_ms": 6500},
            "Dart": {"target_buff": row("Slow", -30), "buff_time_ms": 6000},
        },
    }
    columns, times = rust_engine._buff_rows("made-up", json.dumps(table))
    assert columns == {"Slow": -30, "Haste": 130, "Odd": None}
    assert times["Slow"] == {
        2500: True, 3000: True, 1000: False, 2000: False,
        4000: False, 4500: False, 6000: False, 6500: False,
    }
    assert times["Haste"] == {4000: False, 900: False, 500: True}
    assert times["Odd"] == {100: True}


def with_spawn_speed(arm: str | None) -> Calibration:
    """The default calibration with economy.PRODUCTION_SPAWN_SPEED on ``arm``, or without the
    key (None), as a royalesim before 0.1.69 ships it, whichever ledger is installed."""
    raw = json.loads(json.dumps(default_calibration().raw))
    raw["economy"].pop("PRODUCTION_SPAWN_SPEED", None)
    if arm is not None:
        raw["economy"]["PRODUCTION_SPAWN_SPEED"] = {"value": arm}
    return Calibration(raw)


@needs_core
def test_a_buff_the_card_table_does_not_give_turns_exact_false_at_once() -> None:
    """A producer carrying a buff whose SpawnSpeedMultiplier the count does not know is not
    followed: ``exact`` goes False on the first tick it acts, before any bar can disagree, rather
    than certifying a timer it guessed at. Here the Rage's column is left out."""
    def unknown_rage(law: IncomeLaw) -> IncomeLaw:
        columns = engine().buff_spawn_speeds() or {}
        return law._replace(spawn_speed=tuple(
            sorted((k, None if k == "Rage" else v) for k, v in columns.items())
        ))

    run = play_out(
        engine(), buff_script([(BLUE, "Rage", 150)]), 600, 1,
        decks=(OWN_DECK, FOE_DECK), edit=unknown_rage,
    )
    assert run.buffed >= 60, f"the Rage sat on the Collector {run.buffed} observations"
    assert run.inexact is not None, "exact stayed True through a buff it did not know"
    assert all(tick > run.inexact for tick, _, _ in run.wrong), (
        f"exact went False at {run.inexact}, only once the bars disagreed ({run.wrong[:3]})"
    )


def test_the_spawn_speed_arm_is_read_and_a_ledger_without_it_runs_tick_ms() -> None:
    law = ElixirLaw.load()
    old = IncomeLaw.load(with_spawn_speed(None), law)
    assert old.spawn_speed is None
    assert old.lead == 0
    two = msgspec.msgpack.decode(msgspec.msgpack.encode(msgspec.to_builtins(list(old)[:2])))
    assert old.is_old_header(two), "a royalegym 0.1.36 header is the first two fields"
    assert IncomeLaw.load(with_spawn_speed("tick_ms"), law) == old
    columns = {"Rage": 130, "Poison": 0, "SomeHeroRow": None}
    times = {"Rage": {1000: False}, "Poison": {8000: True}, "SomeHeroRow": {500: True}}
    buffed = IncomeLaw.load(with_spawn_speed("buffed"), law, None, columns, times)
    assert buffed.spawn_speed == (("Poison", 0), ("Rage", 130), ("SomeHeroRow", None))
    # The times of the kinds whose column moves the timer, the rest being of no use.
    assert buffed.buff_times == (("Rage", ((1000, False),)),)
    assert not buffed.is_old_header(two), "a 0.1.36 memory never followed the buffs"
    assert IncomeLaw.load(with_spawn_speed("tick_ms"), law, None, columns, times) == old
    # Not given any column, the buffed arm follows none: every buff is unknown.
    assert IncomeLaw.load(with_spawn_speed("buffed"), law).spawn_speed == ()
    # Not given the times, it dates none.
    assert IncomeLaw.load(with_spawn_speed("buffed"), law, None, columns).buff_times == ()
    # An override wins over the file, and the countdown's arm is read.
    over = {"economy.PRODUCTION_SPAWN_SPEED": "buffed"}
    assert IncomeLaw.load(with_spawn_speed(None), law, over, columns, times) == buffed
    short = {"status.BUFF_EXPIRY_TICK_ALIGNMENT": "one_tick_short"}
    assert IncomeLaw.load(with_spawn_speed(None), law, short).lead == 1
    assert not IncomeLaw.load(with_spawn_speed(None), law, short).is_old_header(two), (
        "a 0.1.36 memory counted down on the default countdown"
    )
    for key, arm in (
        ("economy.PRODUCTION_SPAWN_SPEED", "hit_speed_column"),
        ("status.BUFF_EXPIRY_TICK_ALIGNMENT", "two_ticks_short"),
    ):
        with pytest.raises(ValueError, match=key):
            IncomeLaw.load(with_spawn_speed("buffed"), law, {key: arm})


def test_spawn_speed_pct_is_the_engines_composition() -> None:
    """The strongest speed-up times the strongest slow, truncated; a blank column skipped
    (RoyaleSim status.rs ``compose``, as ``mana_pass`` reads it through ``production_step``)."""
    assert spawn_speed_pct([]) == 100
    assert spawn_speed_pct([130]) == 130
    assert spawn_speed_pct([-30]) == 70
    assert spawn_speed_pct([130, -30]) == 91  # 130 * 70 // 100; a 50 ms step then 45
    assert spawn_speed_pct([130, 170, 130]) == 170  # two Rages are one Rage
    assert spawn_speed_pct([-30, -35]) == 65
    assert spawn_speed_pct([-100, 130]) == 0
    assert spawn_speed_pct([0, 100]) == 100


@needs_core
def test_the_engine_names_each_buffs_spawn_speed_column() -> None:
    e = engine()
    columns = e.buff_spawn_speeds()
    assert columns is not None
    assert set(columns) == set(e.buff_kinds() or ())

    def of(row: str) -> int | None:
        return columns[next(k for k in columns if row in k.split("|"))]

    assert (of("Rage"), of("IceWizardSlowDown"), of("Freeze"), of("ZapFreeze")) == (
        130, -30, -100, -100
    )
    assert of("Poison") == 0, "Poison slows the walk, not the spawn clock"


@needs_core
def test_the_builder_refuses_an_engine_that_cannot_say_its_buffs_columns() -> None:
    class Mute(RustEngine):
        def buff_spawn_speeds(self):  # type: ignore[override]
            return None

    e = Mute()
    ENGINE_CARDS[0] = e.cards()
    with pytest.raises(ValueError, match="PRODUCTION_SPAWN_SPEED"):
        SpatialObsBuilder(elixir_income=True, calibration=with_spawn_speed("buffed")).bind(
            e, parser_for(e)
        )
    # Where the timer ignores buffs the columns are not needed.
    SpatialObsBuilder(elixir_income=True, calibration=with_spawn_speed("tick_ms")).bind(
        e, parser_for(e)
    )


# A battle both the released royalegym 0.1.36 and this one play to the same state: Blue's
# Collector, then Red's Zap on it. Run as a script under the old package by
# ``test_a_memory_saved_by_royalegym_0136``, and imported by it.
_OLD_BATTLE = r"""
import json, sys
from royalegym.action import TileActionParser
from royalegym.obs import SpatialObsBuilder
from royalegym.protocol import (
    BLUE, RED, TEAMS, DeployCommand, MatchSetup, ShuffleMode, default_calibration,
)
from royalegym.rust_engine import RustEngine

OWN = ["Knight", "Elixir Collector", "Archer", "Giant", "Minions", "Fireball", "Zap", "Cannon"]
FOE = ["Knight", "Zap", "Archer", "Giant", "Minions", "Fireball", "Musketeer", "Cannon"]


def overrides():
    economy = default_calibration().raw.get("economy", {})
    return ({"economy.PRODUCTION_SPAWN_SPEED": "tick_ms"}
            if "PRODUCTION_SPAWN_SPEED" in economy else {})


def battle():
    e = RustEngine(calibration_overrides=overrides())
    ids = {c.name: c.card_id for c in e.cards()}
    e.reset(7, MatchSetup(
        decks=[[ids[n] for n in OWN], [ids[n] for n in FOE]], shuffle=ShuffleMode.NONE,
        elixir_milli=[10000, 6000], start_tick=e.rules().deploy_lockout_ticks,
    ))
    return e, ids


def step(e, ids, start):
    # One tick. The engine deals no Collector to an opening hand, so Blue plays its Knight
    # first to draw it, then the Collector once it holds it; Red Zaps the Collector once it
    # stands. Each play leaves its card's hand, so none repeats.
    s = e.state()
    t = e.arena().subtile
    blue, red = s.players[BLUE], s.players[RED]
    coll = ids["Elixir Collector"]
    built = [x for x in s.entities if x.team == BLUE and x.card_id == coll]
    cmds = []
    if s.tick == start:
        cmds.append(DeployCommand(BLUE, blue.hand.index(ids["Knight"]), 15 * t + t // 2,
                                  2 * t + t // 2))
    elif coll in blue.hand and not built and blue.elixir_milli >= 6000:
        cmds.append(DeployCommand(BLUE, blue.hand.index(coll), 3 * t + t // 2, 12 * t + t // 2))
    if built and built[0].deploy_ticks == 0 and ids["Zap"] in red.hand:
        cmds.append(DeployCommand(RED, red.hand.index(ids["Zap"]), built[0].x, built[0].y))
    e.step(cmds, 1)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    # royalegym 0.1.36 refuses an engine that sends an extra unit value it does not know, such
    # as royalesim 0.1.71's spawn_speed_pct, appended after the seven it knows. This battle
    # never asks for them, so the engine is shown those seven.
    import royalesim
    known = getattr(royalesim, "ENTITY_EXTRA_FIELDS", None)
    if known is not None:
        royalesim.ENTITY_EXTRA_FIELDS = list(known)[:7]
    e, ids = battle()
    start = e.state().tick
    builder = SpatialObsBuilder(elixir_income=True)
    parser = TileActionParser()
    parser.bind(e)
    builder.bind(e, parser)
    builder.reset(e.state())
    while True:
        step(e, ids, start)
        s = e.state()
        for team in TEAMS:
            builder.memory[team].observe(s, team)
        coll = [x for x in s.entities if x.team == BLUE and x.card_id == ids["Elixir Collector"]]
        if mode == "stunned" and coll and coll[0].stun_ticks >= 3:
            break
        if mode == "settled" and s.tick >= start + 200:
            break
        if s.tick > start + 400:
            sys.exit("the Zap never stunned the Collector")
    import royalegym
    with open(out, "w") as f:
        json.dump({"tick": s.tick, "package": royalegym.__file__,
                   "memory": builder.save_memory().hex()}, f)
"""


def _old_package(tmp: Path) -> Path | None:
    """The released royalegym 0.1.36, from this repository's tag, or None where the tag is not
    in the checkout (a shallow clone)."""
    root = Path(__file__).resolve().parents[1]
    try:
        tar = subprocess.run(
            ["git", "-C", str(root), "archive", "v0.1.36", "royalegym"],
            capture_output=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    out = tmp / "old"
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(out, filter="data")
    return out


def _saved_like_0136(battle: Any, mode: str) -> dict[str, Any]:
    """What royalegym 0.1.36 saves in ``battle``'s scene (``_OLD_BATTLE``), made with this code
    where the v0.1.36 tag is not in the checkout (a shallow clone): this count's memory of the
    same battle, under the same laws, with what that version saved otherwise: its income law as
    its two fields, as msgpack gives them back; a stun's last tick one earlier, and kept after the
    stun ends where this count clears it; and, mid-stun, the timer a step higher, since it held
    a stunned timer from a tick early (and let it go a tick early, making that up). Checked
    byte for byte against the released code's own save, in both scenes."""
    from royalegym.obs import _pack, _unpack

    e, ids = battle.battle()
    start = e.state().tick
    builder = SpatialObsBuilder(
        elixir_income=True,
        calibration=with_spawn_speed("tick_ms" if battle.overrides() else None),
    )
    builder.bind(e, parser_for(e))
    builder.reset(e.state())
    stun_end: dict[int, int] = {}  # each producer's last stun's end, as this count records it
    while True:
        battle.step(e, ids, start)
        s = e.state()
        for team in TEAMS:
            builder.memory[team].observe(s, team)
            stun_end.update({r[0]: r[5] for r in builder.memory[team].producers if r[5] > 0})
        coll = [x for x in s.entities if x.team == BLUE and x.card_id == ids["Elixir Collector"]]
        if mode == "stunned" and coll and coll[0].stun_ticks >= 3:
            break
        if mode == "settled" and s.tick >= start + 200:
            break
        assert s.tick <= start + 400, "the Zap never stunned the Collector"
    saved = msgspec.msgpack.decode(builder.save_memory())
    saved["laws"]["income_law"] = saved["laws"]["income_law"][:2]
    law = builder.memory[RED].law
    assert law.rate_at(s.tick, s.regular_ticks, s.overtime) == 1
    step = builder.memory[RED].income_law.step_ms[0]
    parts = _unpack(saved["parts"])
    for attrs in parts["memory"].values():
        for record in attrs.get("producers") or ():
            if record[5] > s.tick:
                record[4] += step
            if record[0] in stun_end:
                record[5] = stun_end[record[0]] - 1
    saved["parts"] = _pack(parts)
    return {"tick": s.tick, "memory": msgspec.msgpack.encode(saved).hex()}


@needs_core
@pytest.mark.parametrize("mode", ["settled", "stunned"])
def test_a_memory_saved_by_royalegym_0136(tmp_path: Path, mode: str) -> None:
    """A memory the released royalegym 0.1.36 saved with the income counted, on the engine this
    runs, loaded here into the same battle. Where it was saved with no stun pending it loads,
    and both seats' counts and timers stay the engine's. Where a stun with two ticks or more to
    run held the Collector it is refused, by name: that version held a stunned timer from a
    tick early and let it go a tick early, and this count would not make up the early tick.
    The memory comes from the released code itself (the v0.1.36 tag, run in a subprocess) and,
    alongside it or in a checkout without the tag, from ``_saved_like_0136``; where both are
    made they are the same bytes."""
    import royalesim

    script = tmp_path / "old_battle.py"
    script.write_text(_OLD_BATTLE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("old_battle", script)
    assert spec is not None
    assert spec.loader is not None
    battle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(battle)
    saved = _saved_like_0136(battle, mode)
    old = _old_package(tmp_path)
    if old is not None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(old), str(Path(royalesim.__file__).resolve().parents[1])]
            + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
        out = tmp_path / "saved.json"
        run = subprocess.run(
            [sys.executable, str(script), mode, str(out)], env=env, cwd=tmp_path,
            capture_output=True, text=True, check=False,
        )
        assert run.returncode == 0, run.stderr[-2000:]
        real = json.loads(out.read_text())
        assert Path(real["package"]).resolve().is_relative_to(old.resolve()), real["package"]
        assert (real["tick"], real["memory"]) == (saved["tick"], saved["memory"]), (
            "this code's stand-in for a 0.1.36 save is not what 0.1.36 saves"
        )
    e, ids = battle.battle()
    start = e.state().tick
    while e.state().tick < saved["tick"]:
        battle.step(e, ids, start)
    s = e.state()
    builder = SpatialObsBuilder(
        elixir_income=True,
        calibration=with_spawn_speed("tick_ms" if battle.overrides() else None),
    )
    builder.bind(e, parser_for(e))
    builder.reset(s)
    blob = bytes.fromhex(saved["memory"])
    if mode == "stunned":
        with pytest.raises(ValueError, match=r"0\.1\.36.*stun"):
            builder.load_memory(blob, s)
        return
    builder.load_memory(blob, s)
    assert builder.memory[RED].producers, "no Collector stood when the memory was saved"
    off = []
    for _ in range(400):
        battle.step(e, ids, start)
        s = e.state()
        timers = engine_timers(e)
        for team in TEAMS:
            m = builder.memory[team]
            m.observe(s, team)
            foe = s.players[1 - team].elixir_milli
            if m.enemy_elixir_milli() != foe or not m.exact:
                off.append((s.tick, team, m.enemy_elixir_milli(), foe, m.exact))
            off += [(s.tick, team, "timer", r[4], timers.get(r[0])) for r in m.producers
                    if r[0] in timers and r[4] != timers[r[0]]]
    assert not off, off[:5]


@needs_core
def test_a_memory_whose_income_law_is_not_this_counts_is_refused() -> None:
    """A memory whose income law is only the two fields royalegym 0.1.36 saved is refused,
    naming the law, where this count follows the buffs: that version never did."""
    e = engine()
    builder = SpatialObsBuilder(elixir_income=True, calibration=with_spawn_speed("buffed"))
    builder.bind(e, parser_for(e))
    ids = {c.name: c.card_id for c in e.cards()}
    e.reset(5, MatchSetup(
        decks=[[ids[n] for n in OWN_DECK], [ids[n] for n in FOE_DECK]],
        shuffle=ShuffleMode.NONE, start_tick=e.rules().deploy_lockout_ticks,
    ))
    s = e.state()
    builder.reset(s)
    saved = msgspec.msgpack.decode(builder.save_memory())
    saved["laws"]["income_law"] = saved["laws"]["income_law"][:2]
    with pytest.raises(ValueError, match="income_law"):
        builder.load_memory(msgspec.msgpack.encode(saved), s)


# -- the builder ------------------------------------------------------------------------


@needs_core
def test_the_builder_counts_income_when_asked_and_says_so() -> None:
    from royalegym import ClashParallelEnv

    on = SpatialObsBuilder(elixir_income=True)
    assert on.config()["elixir_income"] is True
    assert "elixir_income" not in SpatialObsBuilder().config()
    ClashParallelEnv(engine=engine(), obs_builder=on).reset(seed=5)
    assert all(m.income is not None for m in on.memory.values())
    if runs_buffed(engine()):
        # The builder hands the count the times that date a slow between observations.
        times = dict(on.memory[BLUE].income_law.buff_times or ())
        slow = next((k for k in times if "IceWizardSlowDown" in k.split("|")), None)
        assert slow is not None, "the builder's count dates no buff"
        assert (2500, True) in times[slow], times[slow]
    off = SpatialObsBuilder()
    ClashParallelEnv(engine=engine(), obs_builder=off).reset(seed=5)
    assert all(m.income is None for m in off.memory.values())


@needs_core
def test_a_saved_memory_with_income_loads_and_counts_on() -> None:
    e = engine()
    builder = SpatialObsBuilder(elixir_income=True)
    builder.bind(e, parser_for(e))
    ids = {c.name: c.card_id for c in e.cards()}
    e.reset(
        5,
        MatchSetup(
            decks=[[ids[n] for n in DECK]] * 2,
            shuffle=ShuffleMode.NONE,
            start_tick=e.rules().deploy_lockout_ticks,
        ),
    )
    s = e.state()
    builder.reset(s)
    script = collector_script()
    saved = None
    for i in range(160):
        e.step(script(s, ids, e.arena().subtile), 10)
        s = e.state()
        for team in TEAMS:
            builder.memory[team].observe(s, team)
        if i == 60:
            assert builder.memory[RED].producers, "no Collector stood when the memory was saved"
            saved = builder.save_memory()
            builder.load_memory(saved, s)
    assert saved is not None
    assert all(builder.counts_are_exact(t) for t in TEAMS)


def test_an_engine_that_does_not_say_what_units_pay_is_refused() -> None:
    class Silent(MockEngine):
        def unit_mana(self):  # type: ignore[override]
            return None

    e = Silent()
    with pytest.raises(ValueError, match="does not say what each unit pays"):
        SpatialObsBuilder(elixir_income=True).bind(e, parser_for(e))


def test_mock_engine_pays_nothing_and_counts_nothing() -> None:
    e = MockEngine()
    b = SpatialObsBuilder(elixir_income=True)
    b.bind(e, parser_for(e))
    assert all(m.income == {} for m in b.memory.values())


def test_off_the_memory_keeps_the_fields_it_always_kept() -> None:
    m = MatchMemory(3, ElixirLaw.load())
    assert not hasattr(m, "producers")
    assert not hasattr(m, "payers")
    m.count_income({}, IncomeLaw.load(default_calibration(), ElixirLaw.load()))
    assert m.producers == []
    assert m.payers == []


def test_an_economy_arm_the_count_does_not_follow_is_refused() -> None:
    cal = default_calibration().with_override("economy.PRODUCTION_AT_CAP", "wasted_timer_runs_on")
    with pytest.raises(ValueError, match="PRODUCTION_AT_CAP"):
        IncomeLaw.load(cal, ElixirLaw.load())
    with pytest.raises(ValueError, match="PRODUCTION_OVERFLOW"):
        IncomeLaw.load(
            default_calibration(),
            ElixirLaw.load(),
            {"economy.PRODUCTION_OVERFLOW": "remainder_held"},
        )


@needs_core
def test_the_engine_says_what_each_unit_pays_on_the_default_table() -> None:
    from royalegym.protocol import card_table_arm

    pays = {"client15535": TABLE_15535_MANA, "client160635007_20261103": TABLE_16635_MANA}
    assert engine().unit_mana() == pays[card_table_arm()]
    for arm, want in pays.items():
        assert engine(calibration_overrides={"cards.CARD_TABLE": arm}).unit_mana() == want


@needs_core
@pytest.mark.parametrize("decision_ms", [50, 500])
def test_a_random_battle_with_collectors_and_golems_stays_exact(decision_ms: int) -> None:
    """Both seats hold an Elixir Collector and an Elixir Golem and play at random, as
    ``test_enemy_queue``'s strict xfail does with the count off: with it on, both seats'
    counts stay exact to the end, through payouts and deaths, one tick or ten per decision."""
    from royalegym import ClashParallelEnv
    from royalegym.state_mutator import DefaultStateMutator

    deck = [
        "Elixir Collector",
        "ElixirGolem",
        "Knight",
        "Archer",
        "Goblins",
        "Musketeer",
        "Arrows",
        "Zap",
    ]
    e = engine()
    names = list(e.unit_types() or [])
    paying = {names.index(n) for n in e.unit_mana() or ()}
    env = ClashParallelEnv(
        e,
        action_parser=TileActionParser(),
        obs_builder=SpatialObsBuilder(elixir_income=True),
        decision_ms=decision_ms,
        state_mutator=DefaultStateMutator(decks=[deck, deck]),
    )
    env.reset(seed=4)
    import numpy as np

    rng = np.random.default_rng(4)
    standing: set[int] = set()
    seen = died = 0
    for _ in range(150_000 // decision_ms):
        if not env.agents:
            break
        acts = {}
        for agent in env.agents:
            legal = np.flatnonzero(env.action_masks(agent))
            legal = legal[legal != 0]
            acts[agent] = int(rng.choice(legal)) if len(legal) and rng.random() < 0.3 else 0
        env.step(acts)
        now = {x.uid for x in env.battle_state.entities if x.unit_type in paying}
        seen += len(now - standing)
        died += len(standing - now)
        standing = now
        for team in TEAMS:
            assert env.obs_builder.counts_are_exact(team), f"seat {team} at {env.battle_state.tick}"
    assert seen >= 4, f"only {seen} paying units stood: the battle lost its point"
    assert died >= 2, f"only {died} paying units died"
