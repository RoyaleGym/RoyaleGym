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

SKIPS
    Without royalesim built. Not a pass.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import NamedTuple

import msgspec
import pytest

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


def play_out(
    engine: RustEngine,
    script: Script,
    ticks: int,
    every: int = 10,
    on: bool = True,
    decks: tuple[Sequence[str], Sequence[str]] = (DECK, DECK),
    edit: Callable[[IncomeLaw], IncomeLaw] | None = None,
):
    """Run ``script`` (commands only at observations, as the env sends them) for ``ticks``,
    observing every ``every`` ticks with both seats' memories (``Run``)."""
    ids = {c.name: c.card_id for c in engine.cards()}
    engine.reset(
        5,
        MatchSetup(
            decks=[[ids[n] for n in deck] for deck in decks],
            shuffle=ShuffleMode.NONE,
            start_tick=engine.rules().deploy_lockout_ticks,
        ),
    )
    mem = counting(engine, on, edit)
    s = engine.state()
    for team in TEAMS:
        mem[team].seed(s, team)
    wrong: list[tuple[int, int, str]] = []
    jumps = [0, 0]
    held = stunned = buffed = 0
    inexact = stun_from = None
    paid: list[int] = []
    paying = set(engine.unit_mana() or ())
    names = engine.unit_types() or []
    column = engine.buff_spawn_speeds() or {}
    for _ in range(ticks // every):
        if s.game_over:
            break
        cmds = script(s, ids, engine.arena().subtile)
        spent = [0, 0]
        for c in cmds:
            spent[c.team] += 1000 * engine.cards()[s.players[c.team].hand[c.hand_slot]].elixir
        before = [s.players[t].elixir_milli for t in TEAMS]
        engine.step(cmds, every)
        s = engine.state()
        for t in TEAMS:
            # A bar never gains more than the regen of ``every`` ticks at 3x without a payout.
            if s.players[t].elixir_milli - before[t] + spent[t] > every * 60:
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
        if on:
            held += any(r[1] == BLUE and r[4] == 0 for r in mem[RED].producers)
        stun = any(
            e.team == BLUE and e.stun_ticks > 0 and names[e.unit_type] in paying
            for e in s.entities
            if e.unit_type >= 0
        )
        stunned += stun
        if stun and stun_from is None:
            stun_from = s.tick
        buffed += any(
            e.team == BLUE
            and names[e.unit_type] in paying
            and any(column.get(n) for n, _ in e.buffs)
            for e in s.entities
            if e.unit_type >= 0
        )
    return Run(mem, wrong, jumps, held, stunned, buffed, inexact, paid, stun_from)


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
@pytest.mark.parametrize("pauses", [True, False])
def test_a_zap_on_the_collector_holds_its_timer_and_the_count_follows(pauses: bool) -> None:
    """A Zap stuns the Collector; with economy.STUN_PAUSES_PRODUCTION its payout timer holds
    through the stun, without it the timer runs on, and either way the count follows. From
    royalesim 0.1.69 the Zap's row also holds the timer under economy.PRODUCTION_SPAWN_SPEED =
    buffed (it carries SpawnSpeed -100), so the running-timer case runs that key's tick_ms arm
    too, where the ledger has the key."""
    overrides: dict[str, object] = {}
    if not pauses:
        overrides["economy.STUN_PAUSES_PRODUCTION"] = False
        if "PRODUCTION_SPAWN_SPEED" in default_calibration().raw.get("economy", {}):
            overrides["economy.PRODUCTION_SPAWN_SPEED"] = "tick_ms"
    e = engine(**({"calibration_overrides": overrides} if overrides else {}))
    run = play_out(e, collector_script(zap_after=100), 1500)
    assert run.stunned >= 1, "the Zap never stunned the Collector"
    assert run.jumps[BLUE] >= 2
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)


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


def buff_script(casts: Sequence[tuple[int, str, int]]) -> Script:
    """Blue cycles to its Collector and plays it at LANE; then each of ``casts`` (side, card,
    ticks after the Collector's play), in order for each side, goes down once it is due and its
    side holds the card and the elixir: an Ice Wizard at LEFT_BRIDGE, any other card on the
    Collector. A side cycles to a due cast with its other cards, and otherwise spends whenever it
    nears the cap, away from the lane, keeping the cards still to come."""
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
            keep = {ids[name] for _, name, _ in todo} | {coll}
            if side == BLUE and state["at"] is None:
                if coll not in p.hand:
                    cmds += spend(BLUE, p, cards, t, keep, FAR, RIGHT_BACK)
                elif p.elixir_milli >= 1000 * cards[coll].elixir:
                    cmds.append(DeployCommand(BLUE, p.hand.index(coll), *tile(*LANE)))
                    state["at"] = s.tick
                continue
            if todo and state["at"] is not None and s.tick >= state["at"] + todo[0][2]:
                card = ids[todo[0][1]]
                if card not in p.hand:
                    cmds += spend(side, p, cards, t, keep, FAR, RIGHT_BACK)
                elif p.elixir_milli >= 1000 * cards[card].elixir:
                    where = LEFT_BRIDGE if todo[0][1] == "IceWizard" else LANE
                    cmds.append(DeployCommand(side, p.hand.index(card), *tile(*where)))
                    state["done"][side] += 1
            elif p.elixir_milli >= 8500:
                cmds += spend(side, p, cards, t, keep, FAR, RIGHT_BACK)
        return cmds

    return script


def runs_buffed(e: RustEngine) -> bool:
    """Whether ``e`` runs a producer's timer at its buffs (economy.PRODUCTION_SPAWN_SPEED =
    buffed, royalesim 0.1.69 on; a ledger without the key runs tick_ms)."""
    law = IncomeLaw.load(default_calibration(), ElixirLaw.load(), e.calibration_overrides)
    return law.spawn_speed is not None


def counted_exactly_with_its_point(
    kw: dict, casts: Sequence[tuple[int, str, int]], ticks: int, every: int
) -> Run:
    """``buff_script(casts)`` played out: both seats' counts equal the engine's bars at every
    observation and stay exact. Under the buffed arm a count blind to buffs goes wrong on the
    same battle (the control), or the scene would pass without the buffs followed."""
    run = play_out(engine(**kw), buff_script(casts), ticks, every, decks=(OWN_DECK, FOE_DECK))
    assert not run.wrong, run.wrong[:5]
    assert all(m.exact for m in run.memories)
    if runs_buffed(engine(**kw)):
        control = play_out(
            engine(**kw), buff_script(casts), ticks, every, decks=(OWN_DECK, FOE_DECK), edit=blind
        )
        assert any(team == RED and what == "enemy" for _, team, what in control.wrong), (
            "a count blind to the buffs stayed right: the scene lost its point"
        )
    return run


@needs_core
@pytest.mark.parametrize(
    ("every", "expiry"),
    [(1, "ceil_from_next_tick"), (10, "ceil_from_next_tick"), (1, "one_tick_short")],
)
def test_a_collector_raged_by_its_own_side_is_counted_exactly(every: int, expiry: str) -> None:
    """Blue's Rage on its own Collector: under the buffed arm its timer steps 65 ms a tick
    while the Rage holds, and the next payout comes some 30 ticks early. Both seats count it, at
    every tick and at the env's 10, and with either countdown of buffs."""
    kw = {"calibration_overrides": {"status.BUFF_EXPIRY_TICK_ALIGNMENT": expiry}}
    run = counted_exactly_with_its_point(kw, [(BLUE, "Rage", 150)], 1200, every)
    assert run.buffed * every >= 60, f"the Rage sat on the Collector {run.buffed} observations"
    assert run.jumps[BLUE] >= 3, f"the Collector paid {run.jumps[BLUE]} times"


@needs_core
@pytest.mark.parametrize("every", [1, 10])
def test_a_collector_slowed_by_an_enemy_ice_wizard_is_counted_exactly(every: int) -> None:
    """Red's Ice Wizard shoots Blue's Collector, each shot slowing its timer to 35 ms a tick for
    2.5 s, until it falls: its payout comes some 60 ticks late, and then its death pays."""
    run = counted_exactly_with_its_point({}, [(RED, "IceWizard", 150)], 1000, every)
    assert run.buffed * every >= 200, f"the slow sat on the Collector {run.buffed} observations"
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
    than certifying a timer it guessed at. Here the Rage's column is withheld."""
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
    assert old.header() == tuple(old)[:2], "a royalegym 0.1.36 header has the two fields"
    assert IncomeLaw.load(with_spawn_speed("tick_ms"), law) == old
    columns = {"Rage": 130, "Poison": 0, "SomeHeroRow": None}
    times = {"Rage": {1000: False}, "Poison": {8000: True}, "SomeHeroRow": {500: True}}
    buffed = IncomeLaw.load(with_spawn_speed("buffed"), law, None, columns, times)
    assert buffed.spawn_speed == (("Poison", 0), ("Rage", 130), ("SomeHeroRow", None))
    # The times of the kinds whose column moves the timer, the rest being of no use.
    assert buffed.buff_times == (("Rage", ((1000, False),)),)
    assert len(buffed.header()) == 5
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


@needs_core
@pytest.mark.parametrize("arm", ["tick_ms", "buffed"])
def test_a_memory_saved_before_buffs_were_followed(arm: str) -> None:
    """royalegym 0.1.36 saved the income law as its two fields. Where the timer ignores buffs
    the header still holds those two, so a memory it saved loads; where it runs at them the
    header also holds the columns, and a memory without them is refused, naming the law."""
    e = engine()
    builder = SpatialObsBuilder(elixir_income=True, calibration=with_spawn_speed(arm))
    builder.bind(e, parser_for(e))
    ids = {c.name: c.card_id for c in e.cards()}
    e.reset(
        5,
        MatchSetup(
            decks=[[ids[n] for n in OWN_DECK], [ids[n] for n in FOE_DECK]],
            shuffle=ShuffleMode.NONE,
            start_tick=e.rules().deploy_lockout_ticks,
        ),
    )
    s = e.state()
    builder.reset(s)
    script = buff_script([(BLUE, "Rage", 60)])
    for _ in range(40):
        e.step(script(s, ids, e.arena().subtile), 10)
        s = e.state()
        for team in TEAMS:
            builder.memory[team].observe(s, team)
    assert builder.memory[RED].producers, "no Collector stood when the memory was saved"
    saved = msgspec.msgpack.decode(builder.save_memory())
    saved["laws"]["income_law"] = saved["laws"]["income_law"][:2]
    old = msgspec.msgpack.encode(saved)
    if arm == "tick_ms":
        builder.load_memory(old, s)
        assert all(len(r) == 6 for r in builder.memory[RED].producers)
    else:
        with pytest.raises(ValueError, match="income_law"):
            builder.load_memory(old, s)


# -- the builder ------------------------------------------------------------------------


@needs_core
def test_the_builder_counts_income_when_asked_and_says_so() -> None:
    from royalegym import ClashParallelEnv

    on = SpatialObsBuilder(elixir_income=True)
    assert on.config()["elixir_income"] is True
    assert "elixir_income" not in SpatialObsBuilder().config()
    ClashParallelEnv(engine=engine(), obs_builder=on).reset(seed=5)
    assert all(m.income is not None for m in on.memory.values())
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
