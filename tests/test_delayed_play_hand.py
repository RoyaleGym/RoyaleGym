"""match.DELAYED_PLAY_HAND (royalesim 0.1.60): when a delayed play's card leaves the hand.

Under a command delay a play is accepted on its touch and runs ``delay`` ticks later. Under
``cycles_at_run`` its card holds its slot until the run; under ``client16635_cycles_at_touch``
(client 16.635) the card cycles at the touch, the slot refilled at once, while the elixir, the
units and the Mirror's record still wait for the run. The run is the public event: the units
appear, the spell is cast.

So ``MatchMemory`` must not take a play from the hand changing when a delay is on: under the touch
arm that is the hidden touch. With the engine's run reports (``RustEngine.step_commands_run``,
which the env hands to every builder) it takes each play from its run: charged at the tick it ran,
seen by the enemy then, never charged when the engine refused it at its run. The player's OWN
cycle still follows the own hand, which the player sees. These tests drive the real memory with
states built for each arm on MockEngine's cards, so they run without the engine and grade both
arms the same way. tests/test_command_delay.py plays the arm the installed engine ships.
"""

from __future__ import annotations

import msgspec
import pytest

from royalegym.mock_engine import MockEngine
from royalegym.obs import MatchMemory
from royalegym.protocol import EMPTY_CARD, MatchSetup, default_elixir_law

DELAY, STEP = 21, 10
ARMS = ("cycles_at_run", "client16635_cycles_at_touch")


class _Battle:
    """One Blue play of hand slot 0 at tick T0, run at T0 + DELAY, as each arm shows it."""

    def __init__(self, arm: str, start_elixir: int = 5000, refused: bool = False) -> None:
        self.eng = MockEngine()
        self.eng.reset(1, MatchSetup(decks=[list(range(8)), list(range(8))],
                                     elixir_milli=[start_elixir, start_elixir], start_tick=200))
        self.base = self.eng.state()
        self.law = default_elixir_law()
        self.cards = self.eng.cards()
        self.arm, self.refused = arm, refused
        self.t0 = self.base.tick
        self.start = start_elixir
        blue = self.base.players[0]
        self.card = blue.hand[0]
        self.cost = 0 if refused else self.cards[self.card].elixir
        self.next_card = blue.next_card

    @property
    def run_tick(self) -> int:
        return self.t0 + DELAY

    def _bar(self, t: int, cost: int) -> int:
        reg, ot = self.base.regular_ticks, self.base.overtime
        fine = self.law.seed_fine(self.start)
        if t <= self.run_tick or not cost:
            fine, _ = self.law.advance(fine, 0, self.t0, t, reg, ot)
            return self.law.to_milli(fine)
        fine, _ = self.law.advance(fine, 0, self.t0, self.run_tick, reg, ot)
        fine, _ = self.law.advance(fine, cost, self.run_tick, t, reg, ot)
        return self.law.to_milli(fine)

    def state(self, t: int):
        blue = self.base.players[0]
        touched, ran = t > self.t0, t > self.run_tick
        hand = list(blue.hand)
        # The touch arm cycles at the touch; the run arm at the run, unless the run was refused.
        if (self.arm == ARMS[1] and touched) or (self.arm == ARMS[0] and ran and not self.refused):
            hand[0] = self.next_card
        pending = [] if (ran or not touched) else [
            [0, self.card, 0, 0, self.run_tick - t, self.cards[self.card].elixir]]
        p0 = msgspec.structs.replace(
            blue, hand=hand, pending=pending, pending_cost=sum(r[5] for r in pending),
            elixir_milli=self._bar(t, self.cost))
        p1 = msgspec.structs.replace(self.base.players[1], elixir_milli=self._bar(t, 0))
        return msgspec.structs.replace(self.base, tick=t, players=[p0, p1])

    def runs(self, prev: int, t: int):
        """The engine's run report for a step from ``prev`` to ``t``."""
        if prev <= self.run_tick < t:
            return [(self.run_tick, 0, "deploy", self.card, 9 if self.refused else 0)]
        return []

    def memories(self, seed_at: int | None = None):
        mems = {}
        for team in (0, 1):
            m = MatchMemory(len(self.cards), self.law)
            m.bind(self.cards)
            m.seed(self.state(self.t0 if seed_at is None else seed_at), team)
            m.delay = [DELAY, DELAY]
            mems[team] = m
        return mems

    def play_out(self, mems, start: int | None = None, steps: int = 5):
        """Step the memories one observation at a time, yielding (tick, state, runs) after each, so
        a caller checks each memory as it stands at that state."""
        prev = self.t0 if start is None else start
        for t in range(prev + STEP, prev + steps * STEP + 1, STEP):
            s, runs = self.state(t), self.runs(prev, t)
            for team, m in mems.items():
                m.observe(s, team, runs=runs)
            yield t, s, runs
            prev = t


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("start", [5000, 10000], ids=["mid-bar", "full-bar"])
def test_both_counts_stay_exact_under_either_arm(arm, start):
    """The play is paid at its run under both arms, so each seat's count of each bar is the bar,
    every step, from a mid bar and from a full one (where a count paid early would stop leaking
    at the cap while the real bar still does)."""
    b = _Battle(arm, start)
    mems = b.memories()
    for t, s, _ in b.play_out(mems):
        assert mems[1].enemy_elixir_milli() == s.players[0].elixir_milli, (arm, t)
        assert mems[0].own_elixir_milli() == s.players[0].elixir_milli, (arm, t)
    assert mems[0].exact
    assert mems[1].exact


@pytest.mark.parametrize("arm", ARMS)
def test_the_enemy_sees_the_play_at_its_run_not_its_touch(arm):
    """The fair memory: a human sees the units at the run. Under the touch arm the hidden hand
    changes at the touch, and nothing the enemy's memory shows may move before the run."""
    b = _Battle(arm)
    mems = b.memories()
    seen = {t: (mems[1].foe_plays, int(mems[1].foe_seen[b.card]))
            for t, _, _ in b.play_out(mems)}
    for t, (plays, flag) in seen.items():
        want = int(t > b.run_tick)
        assert (plays, flag) == (want, want), (arm, t, seen)
    assert mems[1].foe_recent == [b.card]


@pytest.mark.parametrize("arm", ARMS)
def test_a_play_refused_at_its_run_is_never_charged(arm):
    """The engine checks a delayed play again when it runs; one it refuses then is not paid. Under
    the touch arm its card has cycled anyway, so the hand cannot say whether it was paid."""
    b = _Battle(arm, refused=True)
    mems = b.memories()
    for t, s, _ in b.play_out(mems):
        assert mems[1].enemy_elixir_milli() == s.players[0].elixir_milli, (arm, t)
    assert mems[0].exact
    assert mems[1].exact
    assert mems[1].foe_plays == 0, "the enemy saw a play that never appeared"


@pytest.mark.parametrize("arm", ARMS)
def test_a_memory_seeded_while_a_play_waits_charges_it_at_its_run(arm):
    """A start in the middle of a wait (a snapshot without its memory, a re-seed): under the touch
    arm the card has already left the hand, so only the run can say the play was made."""
    b = _Battle(arm)
    mid = b.t0 + STEP
    mems = b.memories(seed_at=mid)
    for t, s, _ in b.play_out(mems, start=mid, steps=4):
        assert mems[1].enemy_elixir_milli() == s.players[0].elixir_milli, (arm, t)
    assert mems[0].exact
    assert mems[1].exact


def test_the_own_cycle_follows_the_own_hand_at_the_touch():
    """The player sees its own touch: under the touch arm the played card is at the back of its own
    queue from the touch, before the run pays for it."""
    b = _Battle(ARMS[1])
    mems = b.memories()
    t, s, _ = next(iter(b.play_out(mems, steps=1)))
    assert t < b.run_tick, "vacuous: the step reached the run"
    own = mems[0]
    assert own.own_last_card == b.card
    assert b.card in own.own_cycle
    assert own.own_elixir_milli() == s.players[0].elixir_milli, "paid before its run"


def test_without_run_reports_the_hand_still_names_the_play():
    """A caller that drives the memory without the engine's run reports keeps the old reading,
    which is right under the run arm: the play is taken from the hand changing at its run."""
    b = _Battle(ARMS[0])
    mems = b.memories()
    prev = b.t0
    for t in range(b.t0 + STEP, b.t0 + 5 * STEP + 1, STEP):
        s = b.state(t)
        for team, m in mems.items():
            m.observe(s, team)
        assert mems[1].enemy_elixir_milli() == s.players[0].elixir_milli, t
        prev = t
    assert prev > b.run_tick
    assert mems[1].foe_plays == 1
    assert mems[1].exact


def test_under_a_delay_the_enemy_hand_is_not_read():
    """With run reports and a delay, whether an enemy slot waits for its refill depends on a touch
    the client does not show: the memory keeps no enemy hand, so ``enemy_queue`` counts none."""
    b = _Battle(ARMS[1])
    mems = b.memories()
    list(b.play_out(mems, steps=1))
    assert mems[1].foe_hand == []
    assert EMPTY_CARD not in mems[1].foe_hand
