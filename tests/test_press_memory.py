"""MatchMemory charges an ability press what it cost (found by the docs session, 2026-09-29).

WHY IT EXISTS
    A press of an ability button (a hero's, a champion's) is paid from the bar and changes no
    hand slot, and MatchMemory read plays only from hand slots. So the counted enemy bar read
    high by the press's cost from then on, and ``exact`` went False for the match: the docs
    session's finder measured one Golden Knight press by Red leaving Blue's count at 3571
    against a real 2571. The press is public (the charge turns spent, or the button goes dark
    while its unit stands; in the game you see the ability), so the count can charge it.

WHAT IT CHECKS
    a. Against the engine, a champion: both seats play it and press it when the engine takes
       it; each seat's memory, observing every tick, keeps its enemy count equal to the
       engine's enemy bar and stays ``exact``, through the press, the ability and the
       cooldown. The Golden Knight, whose row reads spent from his press (royalesim 0.1.68),
       and the Boss Bandit, whose first press only darkens her button: her charge comes back.
    b. The same for a hero (the Hero Musketeer), whose press spends its one charge.
    c. A champion's button going dark because he DIED is not a press: nothing is charged,
       even while another unit of his card stands (an evolved Archer Queen's Rangers). A
       Clone's copy of the Boss Bandit dying as she presses does not hide her press, and a
       hero's button going dark unpressed (its window closing) is not one.
    d. The dated path RoyaleImitate uses (``advance``) charges the presses it is given.
    e. On royalesim 0.1.68's Season 90 table, an evolved Archer Queen killed unpressed beside
       her Rangers, in a real battle: no press is charged.
    f. A press the engine gives back (its unit dead before the effect) is credited on its tick,
       capped where the bar is; the env hands the engine's report to its memories, and on an
       engine that reports it a Hero Musketeer pressed and killed before her turret keeps both
       counts exact.

SKIPS
    Without royalesim built, or on an engine with no champion or hero button. Not a pass.
"""

from __future__ import annotations

import msgspec
import numpy as np
import pytest

from royalegym.obs import MatchMemory
from royalegym.protocol import (
    BLUE,
    HAND_SIZE,
    RED,
    TEAMS,
    DeployCommand,
    DeployStatus,
    ElixirLaw,
    EntityKind,
    EntityState,
    MatchSetup,
    ShuffleMode,
    ability_row,
    to_engine,
)
from royalegym.rust_engine import (
    CORE_IMPORT_ERROR,
    RustEngine,
    _core,
    client_overrides,
    core_available,
)

needs_core = pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
FILLERS = ("Knight", "Archer", "Giant", "Minions", "Fireball", "Zap", "Cannon")


def memories(engine: RustEngine) -> list[MatchMemory]:
    out = []
    for _ in TEAMS:
        m = MatchMemory(len(engine.cards()), ElixirLaw.load())
        m.bind(engine.cards())
        out.append(m)
    return out


def press_through(engine: RustEngine, placements, ticks: int) -> tuple[list[str], dict[int, int]]:
    """Put ``placements`` (card name, own-frame tile) down for both seats, then press button 0
    whenever the engine takes it, observing every tick with both seats' memories. Returns the
    steps where a count left the engine's bar or a memory stopped being exact, and the tick of
    each seat's first press."""
    ids = {c.name: c.card_id for c in engine.cards()}
    a, t = engine.arena(), engine.arena().subtile
    mems = memories(engine)
    problems: list[str] = []
    pressed: dict[int, int] = {}

    def look(what: str) -> None:
        s = engine.state()
        for team, m in zip(TEAMS, mems, strict=True):
            m.observe(s, team)
            foe = s.players[1 - team]
            if m.enemy_elixir_milli() != foe.elixir_milli or not m.exact:
                problems.append(
                    f"{what}, tick {s.tick}, seat {team}: counted enemy bar "
                    f"{m.enemy_elixir_milli()}, engine {foe.elixir_milli}, exact {m.exact}"
                )

    look("start")
    for name, (tx, ty) in placements:
        s = engine.state()
        cmds = [
            DeployCommand(team, s.players[team].hand.index(ids[name]),
                          *to_engine(a, team, tx * t + t // 2, ty * t + t // 2))
            for team in TEAMS
        ]
        assert [r.status for r in engine.step(cmds, 1)] == [DeployStatus.OK] * 2
        look(f"after {name}")
    for _ in range(ticks):
        s = engine.state()
        cmds = [
            DeployCommand(team, HAND_SIZE, 0, 0) for team in TEAMS
            if team not in pressed
            and engine.check_deploy(DeployCommand(team, HAND_SIZE, 0, 0)) == DeployStatus.OK
        ]
        for c in cmds:
            pressed[c.team] = s.tick
        results = engine.step(cmds, 1)
        assert all(r.status == DeployStatus.OK for r in results), results
        look("pressed" if cmds else "waiting")
    return problems, pressed


def battle(engine: RustEngine, first: str, forms=None) -> None:
    ids = {c.name: c.card_id for c in engine.cards()}
    deck = [ids[first], *(ids[n] for n in FILLERS)]
    engine.reset(1, MatchSetup(
        decks=[deck, deck], shuffle=ShuffleMode.NONE, forms=forms,
        elixir_milli=[10000, 10000], start_tick=engine.rules().deploy_lockout_ticks,
    ))


@needs_core
@pytest.mark.parametrize(("name", "placements", "ticks"), [
    # Each Golden Knight meets the other seat's Giant: something in reach to dash at. His row
    # reads spent from his press (royalesim 0.1.68).
    ("GoldenKnight", (("GoldenKnight", (3, 13)), ("Giant", (14, 14))), 300),
    # Her first press only darkens her button, which comes back: the reader's other branch.
    # No Giant: her 6 and its 5 exceed one bar.
    ("BossBandit", (("BossBandit", (3, 13)),), 600),
])
def test_a_champion_press_is_charged_to_the_count(name, placements, ticks):
    engine = RustEngine()
    if name not in {c.name for c in engine.cards()}:
        pytest.skip(f"SKIPPED, NOT PASSED: this catalogue holds no {name}")
    battle(engine, name)
    if not engine.state().players[0].abilities:
        pytest.skip(f"SKIPPED, NOT PASSED: this engine gives the {name} no button")
    problems, pressed = press_through(engine, placements, ticks)
    assert set(pressed) == set(TEAMS), f"a seat never pressed: {pressed}"
    assert problems == [], problems[:6]


@needs_core
def test_a_hero_press_is_charged_to_the_count():
    engine = RustEngine()
    battle(engine, "Musketeer", forms=[[2] + [0] * 7, [2] + [0] * 7])
    if not engine.state().players[0].abilities:
        pytest.skip("SKIPPED, NOT PASSED: this engine has no hero button")
    problems, pressed = press_through(engine, (("Musketeer", (9, 10)),), 200)
    assert set(pressed) == set(TEAMS), f"a seat never pressed: {pressed}"
    assert problems == [], problems[:6]


@needs_core
def test_a_champion_going_dark_because_he_died_is_not_charged():
    """The same step twice from one start, differing only in whether the Golden Knight still
    stands when his button goes dark: standing, it is a press and costs its elixir; gone, it
    is his death and costs nothing, even while another unit of his card stands through both
    observations (as an evolved Archer Queen's Rangers carry her card and outlive her)."""
    engine = RustEngine()
    if "GoldenKnight" not in {c.name for c in engine.cards()}:
        pytest.skip("SKIPPED, NOT PASSED: this catalogue holds no Golden Knight")
    gk = next(c.card_id for c in engine.cards() if c.name == "GoldenKnight")
    battle(engine, "GoldenKnight")
    start = engine.state()
    if not start.players[1].abilities:
        pytest.skip("SKIPPED, NOT PASSED: this engine gives the Golden Knight no button")
    row = [*start.players[1].abilities[0]]
    lit, dark = [1, *row[1:]], [0, *row[1:]]
    knight = EntityState(
        uid=10**6, team=1, kind=EntityKind.TROOP, card_id=gk, tower_slot=-1, x=0, y=0,
        hp=1000, max_hp=1000, radius=1, flying=False, deploy_ticks=0,
    )

    escort = msgspec.structs.replace(knight, uid=10**6 + 1)

    def state(tick: int, rows, standing: bool, elixir: int, escorted: bool = False):
        red = msgspec.structs.replace(start.players[1], abilities=[rows], elixir_milli=elixir)
        ents = [*start.entities, knight] if standing else list(start.entities)
        if escorted:
            ents.append(escort)
        return msgspec.structs.replace(start, tick=tick, players=[start.players[0], red],
                                       entities=ents)

    counted = {}
    for standing in (True, False):
        m = memories(engine)[0]
        m.observe(state(start.tick, lit, True, 3000), 0)
        m.observe(state(start.tick + 10, dark, standing, 3000), 0)
        counted[standing] = m.enemy_elixir_milli()
    cost = ability_row(row).cost
    assert counted[False] - counted[True] == cost * 1000, (counted, cost)

    # Another unit of his card stands at both observations: he is gone, so it is his death.
    m = memories(engine)[0]
    m.observe(state(start.tick, lit, True, 3000, escorted=True), 0)
    m.observe(state(start.tick + 10, dark, False, 3000, escorted=True), 0)
    assert m.enemy_elixir_milli() == counted[False], (m.enemy_elixir_milli(), counted)

    # Pressed AND killed inside one gap: the rows show only the death, so they charge
    # nothing, and the env's accepted presses (``observe(presses=)``) charge it all the same.
    for given, want in ((None, counted[False]), ([(1, 0)], counted[True])):
        m = memories(engine)[0]
        m.observe(state(start.tick, lit, True, 3000), 0)
        m.observe(state(start.tick + 10, dark, False, 3000), 0, given)
        assert m.enemy_elixir_milli() == want, (given, m.enemy_elixir_milli(), want)


@needs_core
def test_the_env_hands_its_memories_the_presses_it_saw_accepted():
    """ClashParallelEnv gives the observation builder each step's accepted presses, so a
    unit pressed and killed inside one step is still charged (the integrator session's
    probe: a Golden Knight pressed and killed in one HalfTile step left Blue's count 1000
    high and exact False for the rest of the battle)."""
    from royalegym.action import TileActionParser
    from royalegym.env import ClashParallelEnv

    engine = RustEngine()
    if "GoldenKnight" not in {c.name for c in engine.cards()}:
        pytest.skip("SKIPPED, NOT PASSED: this catalogue holds no Golden Knight")
    ids = {c.name: c.card_id for c in engine.cards()}
    deck = [ids["GoldenKnight"], *(ids[n] for n in FILLERS)]
    env = ClashParallelEnv(engine, action_parser=TileActionParser(ability_buttons=True))
    setup = MatchSetup(decks=[deck, deck], shuffle=ShuffleMode.NONE,
                       start_tick=engine.rules().deploy_lockout_ticks)
    obs, _ = env.reset(seed=1, options={"setup": setup})
    parser = env.action_parser
    slot = env.battle_state.players[1].hand.index(ids["GoldenKnight"])
    obs, *_ = env.step({"blue": 0, "red": parser.encode(slot, 3, 13)})
    seen = []
    for _ in range(60):
        press = parser.n_tile_actions if obs["red"]["action_mask"][parser.n_tile_actions] else 0
        obs, *_ = env.step({"blue": 0, "red": press})
        seen.append(env.obs_builder.presses)
        if press:
            break
    assert seen[-1] == [(1, 0)], seen[-3:]
    assert all(m.exact for m in env.obs_builder.memory.values())


def test_the_dated_path_charges_the_presses_it_is_given():
    law = ElixirLaw.load()
    m = MatchMemory(4, law)
    m.bind([])
    m.start(100, 5000, 5000, [0, 1, 2, 3], 0, [0, 1, 2, 3])
    m.advance(110, 3600, False, [], [], foe_presses=[(100, 2)])
    n = MatchMemory(4, law)
    n.bind([])
    n.start(100, 5000, 5000, [0, 1, 2, 3], 0, [0, 1, 2, 3])
    n.advance(110, 3600, False, [], [])
    assert n.enemy_elixir_milli() - m.enemy_elixir_milli() == 2000


@needs_core
def test_an_evolved_archer_queen_killed_beside_her_rangers_is_no_press():
    """royalesim 0.1.68's Season 90 table: an evolved Archer Queen comes down with two Rangers
    that carry her card. Killed unpressed while a Ranger stands, her button goes dark, and a
    reader that took any unit of her card for her charged a press nobody made: the count read
    1000 low until that side's bar next filled, and ``exact`` went False for the rest of the
    match. Blue keeps its Queen on the board (every second play
    evolved) and never presses; Red drops a card on her whenever it can pay. Both memories
    read every tick off the rows (no ``presses``) and stay equal to the engine's bars."""
    import royalesim

    if tuple(int(p) for p in royalesim.__version__.split(".")[:3]) < (0, 1, 68):
        pytest.skip("SKIPPED, NOT PASSED: royalesim before 0.1.68 has no Season 90 table")
    engine = RustEngine(calibration_overrides=client_overrides("17.456-20261207"))
    ids = {c.name: c.card_id for c in engine.cards()}
    types = engine.unit_types()
    queen = ids["ArcherQueen"]
    cycle = [ids[n] for n in ("Skeletons", "IceSpirits", "Bats", "Knight", "Archer")]
    blue = [queen, *cycle[:3], ids["Zap"], *cycle[3:], ids["Cannon"]]
    red = [ids[n] for n in (
        "Knight", "Archer", "Giant", "Minions", "Fireball", "Zap", "Cannon", "Musketeer"
    )]
    # What Red drops on her, first that it holds and the engine takes.
    drops = [ids[n] for n in (
        "Musketeer", "Knight", "Fireball", "Minions", "Archer", "Giant", "Zap", "Cannon"
    )]
    engine.reset(1, MatchSetup(
        decks=[blue, red], shuffle=ShuffleMode.NONE, forms=[[1] + [0] * 7, [0] * 8],
        elixir_milli=[10000, 10000], start_tick=engine.rules().deploy_lockout_ticks,
    ))
    a, t = engine.arena(), engine.arena().subtile

    def play(team: int, card: int, x: int, y: int) -> DeployCommand | None:
        hand = engine.state().players[team].hand
        if card not in hand:
            return None
        cmd = DeployCommand(team, hand.index(card), x, y)
        return cmd if engine.check_deploy(cmd) == DeployStatus.OK else None

    mems = memories(engine)
    problems: list[tuple[int, int, int, int, bool]] = []
    deaths: list[int] = []
    before = None
    for _ in range(4000):
        s = engine.state()
        if s.game_over:
            break
        for team, m in zip(TEAMS, mems, strict=True):
            m.observe(s, team)
            foe = s.players[1 - team]
            if m.enemy_elixir_milli() != foe.elixir_milli or not m.exact:
                problems.append((s.tick, team, m.enemy_elixir_milli(), foe.elixir_milli, m.exact))
        mine = [types[e.unit_type] for e in s.entities if e.team == BLUE and e.card_id == queen]
        up = [e for e in s.entities if e.team == BLUE and types[e.unit_type] in (
            "ArcherQueen", "ArcherQueen_EV1"
        )]
        row = ability_row(s.players[BLUE].abilities[0])
        if (before is not None and before.available and not row.available and not row.spent
                and not up and "ArcherQueen_EV1_Ranger" in mine):
            deaths.append(s.tick)
        before = row
        if len(deaths) >= 2:
            break
        cmds = []
        if not up:
            c = play(BLUE, queen, *to_engine(a, BLUE, 3 * t + t // 2, 12 * t + t // 2))
            if c is not None:
                cmds.append(c)
        if not cmds and s.players[BLUE].elixir_milli >= 9000:
            for card in cycle:
                c = play(BLUE, card, *to_engine(a, BLUE, 14 * t + t // 2, 3 * t + t // 2))
                if c is not None:
                    cmds.append(c)
                    break
        if up and s.players[RED].elixir_milli >= 5000:
            for card in drops:
                c = play(RED, card, up[-1].x, up[-1].y)
                if c is not None:
                    cmds.append(c)
                    break
        engine.step(cmds, 1)
    assert deaths, "no evolved Archer Queen died beside a standing Ranger: the case never came"
    assert problems == [], problems[:6]


def _watch(engine: RustEngine) -> tuple[list[MatchMemory], list[tuple[int, int, int, int, bool]]]:
    """Both seats' memories and the list ``_look`` fills with each step where a count left the
    engine's bar or stopped being exact."""
    return memories(engine), []


def _look(engine: RustEngine, mems: list[MatchMemory], problems: list) -> None:
    s = engine.state()
    for team, m in zip(TEAMS, mems, strict=True):
        m.observe(s, team)
        foe = s.players[1 - team]
        if m.enemy_elixir_milli() != foe.elixir_milli or not m.exact:
            problems.append((s.tick, team, m.enemy_elixir_milli(), foe.elixir_milli, m.exact))


@needs_core
def test_a_clone_of_the_boss_bandit_dying_as_she_presses_does_not_hide_the_press():
    """Blue's Boss Bandit and a Clone's copy of her both carry her card. Blue presses her first
    charge (her button goes dark: the charge comes back) in the step Red Zaps the 1-hp copy. The
    copy holds no button, so its death is not hers: the press is charged, and both memories,
    reading every tick off the rows, stay on the engine's bars."""
    engine = RustEngine()
    names = {c.name for c in engine.cards()}
    if not {"BossBandit", "Clone"} <= names:
        pytest.skip("SKIPPED, NOT PASSED: this catalogue holds no Boss Bandit or no Clone")
    ids = {c.name: c.card_id for c in engine.cards()}
    blue = [ids[n] for n in (
        "BossBandit", "Clone", "Zap", "Knight", "Archer", "Giant", "Minions", "Cannon"
    )]
    red = [ids[n] for n in (
        "Zap", "Knight", "Archer", "Giant", "Minions", "Cannon", "Fireball", "Musketeer"
    )]
    engine.reset(1, MatchSetup(
        decks=[blue, red], shuffle=ShuffleMode.NONE, elixir_milli=[10000, 10000],
        start_tick=engine.rules().deploy_lockout_ticks,
    ))
    if not engine.state().players[BLUE].abilities:
        pytest.skip("SKIPPED, NOT PASSED: this engine gives the Boss Bandit no button")
    bandit = ids["BossBandit"]
    a, t = engine.arena(), engine.arena().subtile
    mems, problems = _watch(engine)
    _look(engine, mems, problems)

    def hers():
        return [e for e in engine.state().entities if e.team == BLUE and e.card_id == bandit]

    hand = engine.state().players[BLUE].hand
    x, y = to_engine(a, BLUE, 9 * t + t // 2, 10 * t + t // 2)
    assert engine.step([DeployCommand(BLUE, hand.index(bandit), x, y)], 1)[0].status == (
        DeployStatus.OK
    )
    _look(engine, mems, problems)
    while engine.state().players[BLUE].elixir_milli < 3000:
        engine.step([], 1)
        _look(engine, mems, problems)
    (real,) = hers()
    hand = engine.state().players[BLUE].hand
    clone = DeployCommand(BLUE, hand.index(ids["Clone"]), real.x, real.y)
    assert engine.step([clone], 1)[0].status == DeployStatus.OK
    _look(engine, mems, problems)
    for _ in range(60):
        if len(hers()) > 1:
            break
        engine.step([], 1)
        _look(engine, mems, problems)
    copies = [e for e in hers() if e.uid != real.uid]
    assert copies, "the Clone made no copy of her"
    zapped = None
    for _ in range(400):
        s = engine.state()
        press = DeployCommand(BLUE, HAND_SIZE, 0, 0)
        if engine.check_deploy(press) == DeployStatus.OK:
            copy = next(e for e in hers() if e.uid != real.uid)
            zap = DeployCommand(RED, s.players[RED].hand.index(ids["Zap"]), copy.x, copy.y)
            assert [r.status for r in engine.step([press, zap], 1)] == [DeployStatus.OK] * 2
            zapped = copy.uid
            _look(engine, mems, problems)
            break
        engine.step([], 1)
        _look(engine, mems, problems)
    assert zapped is not None, "her button never came on"
    after = engine.state()
    row = ability_row(after.players[BLUE].abilities[0])
    assert (row.available, row.spent) == (0, 0), row  # the dark branch, not a spent charge
    assert zapped not in {e.uid for e in after.entities}, "the Zap left the copy standing"
    assert real.uid in {e.uid for e in after.entities}
    for _ in range(30):
        engine.step([], 1)
        _look(engine, mems, problems)
    assert problems == [], problems[:6]


@needs_core
def test_a_heros_button_going_dark_unpressed_is_not_a_press():
    """A hero's button can go dark with no press: a Hero Tombstone's or a Hero Goblins' window
    closes, a Hero Mega Minion's Warp has no pick. A hero's press turns its charge spent, so a
    dark hero button is never read as one. Both seats deal those heroes and random plays, nobody
    presses a button, and both memories, reading every tick off the rows, stay on the bars."""
    engine = RustEngine()
    cards = engine.cards()
    ids = {c.name: c.card_id for c in cards}
    heroes = ["Tombstone", "MegaMinion", "Goblins"]
    if not set(heroes) <= set(ids):
        pytest.skip("SKIPPED, NOT PASSED: this catalogue lacks a hero card the test deals")
    spells = {c.card_id for c in cards if c.card_kind == "SPELL"}
    a, t = engine.arena(), engine.arena().subtile
    dark = 0
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        order = list(heroes)
        rng.shuffle(order)
        decks = []
        for side in TEAMS:
            pair = [order[side % 3], order[(side + 1) % 3]]
            rest = ["Knight", "Archer", "Zap", "Skeletons", "IceSpirits", "Arrows"]
            decks.append([ids[n] for n in (*pair, *rest)])
        try:
            engine.reset(seed, MatchSetup(
                decks=decks, shuffle=ShuffleMode.NONE, forms=[[2, 2] + [0] * 6] * 2,
                elixir_milli=[7000, 7000], start_tick=engine.rules().deploy_lockout_ticks,
            ))
        except ValueError as exc:
            pytest.skip(f"SKIPPED, NOT PASSED: this engine plays no such hero form: {exc}")
        mems, problems = _watch(engine)
        before = None
        for _ in range(2400):
            s = engine.state()
            if s.game_over:
                break
            _look(engine, mems, problems)
            rows = [[ability_row(r) for r in p.abilities] for p in s.players]
            if before is not None:
                dark += sum(
                    b.available and not r.available and not r.spent
                    for side in TEAMS
                    for b, r in zip(before[side], rows[side], strict=False)
                )
            before = rows
            cmds = []
            for team in TEAMS:
                if rng.random() >= 0.08:
                    continue
                slot = int(rng.integers(4))
                card = s.players[team].hand[slot]
                foes = [e for e in s.entities if e.team != team and e.card_id >= 0]
                if card in spells and foes:
                    e = foes[int(rng.integers(len(foes)))]
                    xy = (e.x, e.y)
                else:
                    xy = to_engine(a, team, int(rng.integers(1, 17)) * t + t // 2,
                                   int(rng.integers(2, 15)) * t + t // 2)
                c = DeployCommand(team, slot, *xy)
                if engine.check_deploy(c) == DeployStatus.OK:
                    cmds.append(c)
            engine.step(cmds, 1)
        assert problems == [], (seed, problems[:6])
    assert dark, "no hero's button went dark unpressed: the case never came"


@needs_core
def test_a_press_given_back_is_credited_on_its_tick_and_capped_where_the_bar_is():
    """``observe``'s ``refunds``: a press and its refund inside one interval cost nothing, a
    press alone costs its row's price, and a refund on a full bar fills it and no further. Its
    tick decides what a full bar keeps around a press paid later in the interval (a command
    delay), each seat credits by team, and a credit never pays for its tick's payments."""
    engine = RustEngine()
    if "GoldenKnight" not in {c.name for c in engine.cards()}:
        pytest.skip("SKIPPED, NOT PASSED: this catalogue holds no Golden Knight")
    gk = next(c.card_id for c in engine.cards() if c.name == "GoldenKnight")
    battle(engine, "GoldenKnight")
    start = engine.state()
    if not start.players[1].abilities:
        pytest.skip("SKIPPED, NOT PASSED: this engine gives the Golden Knight no button")
    cost = ability_row(start.players[1].abilities[0]).cost
    assert cost > 0

    def at(tick: int, elixir: int, foe: int = RED):
        players = list(start.players)
        players[foe] = msgspec.structs.replace(players[foe], elixir_milli=elixir)
        return msgspec.structs.replace(start, tick=tick, players=players)

    t0 = start.tick
    counted = {}
    for name, presses, refunds, bar in (
        ("none", [], None, 3000),
        ("pressed", [(1, 0)], None, 3000),
        ("given back", [(1, 0)], [(t0 + 5, 1, gk, cost)], 3000),
        ("full, given back", [(1, 0)], [(t0 + 5, 1, gk, cost)], 10000),
        ("full, none", [], None, 10000),
    ):
        m = memories(engine)[0]
        m.observe(at(t0, bar), 0)
        m.observe(at(t0 + 10, bar), 0, presses, refunds=refunds)
        counted[name] = m.enemy_elixir_milli()
    assert counted["none"] - counted["pressed"] == 1000 * cost, counted
    assert counted["given back"] == counted["none"], counted
    assert counted["full, given back"] == counted["full, none"] == 10000, counted
    # Another side's refund credits nothing here, and Red's memory credits by team as Blue's
    # does. (Both decks hold the Golden Knight, so both rows cost the same.)
    for seat, refunder, want in (
        (BLUE, BLUE, "pressed"), (RED, BLUE, "none"), (RED, RED, "pressed"),
    ):
        m = memories(engine)[seat]
        m.observe(at(t0, 3000, 1 - seat), seat)
        m.observe(at(t0 + 10, 3000, 1 - seat), seat, [(1 - seat, 0)],
                  refunds=[(t0 + 5, refunder, gk, cost)])
        assert m.enemy_elixir_milli() == counted[want], (seat, refunder, counted)

    # Its tick decides what a full bar keeps. Under a 3-tick delay Red's press is paid 3 ticks
    # into the interval: a refund dated before that falls on the full bar and is lost, one on
    # the press's own tick nets with it, and one after it pays it back.
    def delayed(refund_tick: int | None) -> int:
        m = memories(engine)[0]
        m.delay = [0, 3]
        m.observe(at(t0, 10000), 0)
        back = None if refund_tick is None else [(refund_tick, 1, gk, cost)]
        m.observe(at(t0 + 10, 10000), 0, [(1, 0)], refunds=back)
        return m.enemy_elixir_milli()

    assert delayed(t0 + 5) == delayed(t0 + 3) == 10000, (delayed(t0 + 5), delayed(t0 + 3))
    assert delayed(t0 + 2) == delayed(None) < 10000, (delayed(t0 + 2), delayed(None))

    # A credit on a press's tick never pays for it: the engine pays first.
    m = memories(engine)[0]
    me = start.players[0]
    m.start(t0, 5000, 0, me.hand, me.next_card, start.players[1].hand)
    m.advance(t0 + 1, start.regular_ticks, start.overtime, [], [],
              foe_presses=[(t0, -cost), (t0, cost)])
    assert m.unaffordable[1] == 1, m.unaffordable


class _Refunding(RustEngine):
    """RustEngine that reports one refund, of ``cost`` to Red, on the step after ``after``."""

    def __init__(self, *args, card: int = -1, cost: int = 0, after: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._refund = (card, cost, after)
        self._given = False

    def step_refunds(self):
        card, cost, after = self._refund
        tick = self.state().tick
        if not self._given and tick > after:
            self._given = True
            return [(tick - 1, 1, card, cost)]
        return []


@needs_core
def test_the_engine_hands_on_the_cores_refunds_as_reported():
    """RustEngine.step_refunds reads the core's Battle.step_refunds, in its order, each
    (tick, team, card_id, cost) as ints; None from a core without it."""
    engine = RustEngine()
    mus = {c.name: c.card_id for c in engine.cards()}["Musketeer"]

    class Reporting:  # a core Battle that reports, as royalesim's does from 0.1.71
        def step_refunds(self):
            return [(270, 0, mus, 3), (271, 1, mus, 2)]

    engine._battle = Reporting()
    assert engine.step_refunds() == [(270, BLUE, mus, 3), (271, RED, mus, 2)]
    engine._battle = object()
    assert engine.step_refunds() is None


@needs_core
@pytest.mark.parametrize("per_tick", [False, True], ids=["one call", "per tick"])
def test_the_env_hands_its_memories_the_refunds_the_engine_reports(per_tick: bool):
    """The env gathers the engine's refunds after every engine step and the builder credits
    them: a refund reported for Red raises Blue's count of Red's bar by its cost against the
    same battle with none. On both stepping paths: a recorder that keeps every tick's frame
    steps the engine one tick at a time, and the engine reports only its last step's refunds;
    this stand-in reports on the decision's first tick there and on its last in one call."""
    from royalegym import ClashParallelEnv, DefaultStateMutator
    from royalegym.replay import ReplayRecorder

    ids = {c.name: c.card_id for c in RustEngine().cards()}
    deck = [ids["Knight"], *(ids[n] for n in ("Archer", "Giant", "Minions", "Fireball",
                                                    "Zap", "Cannon", "Musketeer"))]
    counts, bars = [], []
    for cost in (0, 3):
        engine = _Refunding(card=ids["Musketeer"], cost=cost, after=-1)
        recorder = ReplayRecorder(frame_every_tick=True) if per_tick else None
        env = ClashParallelEnv(engine, state_mutator=DefaultStateMutator(decks=[deck, deck]),
                               recorder=recorder)
        env.reset(seed=1)
        start = env.battle_state.tick
        env.step({"blue": 0, "red": 0})
        assert engine._given, "the stand-in never reported its refund"
        when = start if per_tick else start + env.decision_ticks - 1
        assert env.obs_builder.refunds == [(when, 1, ids["Musketeer"], cost)], (
            env.obs_builder.refunds
        )
        env.step({"blue": 0, "red": 0})
        assert env.obs_builder.refunds == [], "a refund was handed on twice"
        counts.append(env.obs_builder.memory[0].enemy_elixir_milli())
        bars.append(env.battle_state.players[1].elixir_milli)
    assert bars[0] == bars[1] < 10000 - 3000, bars  # the engine gave nothing back: a stand-in
    assert counts[1] - counts[0] == 3000, counts


@needs_core
def test_a_hero_killed_before_her_effect_leaves_the_counts_exact_where_the_engine_reports_it():
    """A Hero Musketeer pressed on tick 265, four ticks before Red's tower kills her, never puts
    her turret down, and the engine gives her press back in the step to state 270. On an engine
    that reports it (``RustEngine.step_refunds``), reported on tick 269 as step_commands_run
    dates a run, both memories, fed by the env, stay on the bars. On one that does not, the
    count cannot know: Red's count of Blue's bar reads her 3 elixir low from state 270, and both
    memories turn inexact there, the first wrong observation of the battle. That pins the case
    (the engine still gives the press back here) until every royalesim reports it."""
    from royalegym import ClashParallelEnv
    from royalegym.action import TileActionParser

    reports = hasattr(_core.Battle, "step_refunds")
    engine = RustEngine()
    ids = {c.name: c.card_id for c in engine.cards()}
    fill = ("Knight", "Archer", "Giant", "Minions", "Fireball", "Zap", "Cannon")
    deck = [ids["Musketeer"], *(ids[n] for n in fill)]
    env = ClashParallelEnv(engine, action_parser=TileActionParser(ability_buttons=True),
                           decision_ms=50)
    setup = MatchSetup(
        decks=[deck, deck], shuffle=ShuffleMode.NONE, forms=[[2] + [0] * 7, [0] * 8],
        elixir_milli=[10000, 10000], start_tick=engine.rules().deploy_lockout_ticks,
    )
    obs, _ = env.reset(seed=1, options={"setup": setup})
    parser = env.action_parser
    slot = env.battle_state.players[BLUE].hand.index(ids["Musketeer"])
    obs, *_ = env.step({"blue": parser.encode(slot, 3, 14), "red": 0})
    given_back = pressed = None
    wrong: list[tuple[int, int, int, int, bool]] = []
    for _ in range(400):
        state = env.battle_state
        hers = [e for e in state.entities if e.team == BLUE and e.card_id == ids["Musketeer"]]
        act = 0
        if pressed is None and state.tick >= 265 and hers:
            assert obs["blue"]["action_mask"][parser.n_tile_actions], "her button is off"
            assert hers[0].hp < 100, hers[0].hp  # the battle is deterministic: she is dying
            act = parser.n_tile_actions
            pressed = state.tick
        obs, _, term, trunc, _ = env.step({"blue": act, "red": 0})
        if env.obs_builder.refunds:
            # Dated as step_commands_run dates a run: the state's tick before the step.
            assert [r[0] for r in env.obs_builder.refunds] == [env.battle_state.tick - 1]
            given_back = env.battle_state.tick
        for team in TEAMS:
            m = env.obs_builder.memory[team]
            foe = env.battle_state.players[1 - team].elixir_milli
            if m.enemy_elixir_milli() != foe or not m.exact:
                wrong.append((env.battle_state.tick, team, m.enemy_elixir_milli(), foe, m.exact))
        if term["blue"] or trunc["blue"] or given_back is not None:
            break
        if not reports and env.battle_state.tick >= 280:
            break
    assert pressed is not None, "Blue's hero was gone before tick 265"
    if reports:
        assert given_back is not None, "the engine never gave her press back: the case never came"
        assert wrong == [], wrong[:6]
        return
    assert env.obs_builder.refunds is None, "an engine without the report handed refunds on"
    assert wrong, "the counts stayed exact: the engine no longer gives her press back here"
    first = wrong[0][0]
    red = [w for w in wrong if w[0] == first and w[1] == RED]
    assert first == 270, wrong[:4]
    assert [(foe - counted, exact) for _, _, counted, foe, exact in red] == [(3000, False)], red

