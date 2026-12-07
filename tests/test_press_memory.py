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
       even while another unit of his card stands (an evolved Archer Queen's Rangers).
    d. The dated path RoyaleImitate uses (``advance``) charges the presses it is given.
    e. On royalesim 0.1.68's Season 90 table, an evolved Archer Queen killed unpressed beside
       her Rangers, in a real battle: no press is charged.

SKIPS
    Without royalesim built, or on an engine with no champion or hero button. Not a pass.
"""

from __future__ import annotations

import msgspec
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
    1000 low for the rest of the match. Blue keeps its Queen on the board (every second play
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
