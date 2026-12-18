"""The engine contract: everything the RL layer needs from a battle simulator.

WHY A PROTOCOL
    The Rust engine (the sibling repo, ../RoyaleSim/crates/royalesim) and this RL
    layer are developed in parallel: the RL layer is built and tested against
    ``MockEngine``, and the Rust engine satisfies the SAME ``Engine`` protocol.
    Nothing in ``royalegym`` other than ``mock_engine.py`` knows which engine it is
    driving, so a reward or observation experiment never needs a recompile.

FRAMES AND UNITS
    * Positions are integer SUBTILES in the ENGINE frame: Blue (team 0) defends
      low y, Red (team 1) defends high y. 1 tile = ``Arena.subtile`` subtiles.
    * The OWN frame of a team is the engine frame for Blue, and the engine frame
      rotated 180 degrees for Red: ``x_own = W - x``, ``y_own = H - y`` where W and
      H are the arena size in subtiles. A rotation (not a y-mirror) is used
      because it is what the opponent literally sees across the table: "my left
      princess tower" means the same thing to both players, so one policy can
      play both seats. The shipped tilemap is exactly invariant under this
      rotation with the LEFT/RIGHT lane bits swapped (tests check it).
    * Tower slots (``TowerSlot``) are always named in the owner's own frame.
    * Elixir is reported as integer thousandths (``elixir_milli``). Engines may
      keep a finer internal fraction; affordability is ``elixir_milli >=
      cost * 1000``, which is exact because ``cost * 1000`` is an integer.

NO FLOATS
    Nothing in the contract is a float. ``arena.json`` carries convenience float
    fields (``center_x: 3.5``); this module reads only the integer half-cell
    indices and derives subtile positions from them.

WHAT IS NOT KNOWN
    Several rules the mask and the engine must AGREE on are not in
    calibration.json or arena.json yet (princess tower centre, the river band
    closed to troops, buildings own-half only). They live in ``DeployRules`` /
    ``Arena`` with an explicit ``*_status`` field, so the Rust engine reads the
    same numbers the mask does rather than both sides inventing their own. See
    ``DeployRules`` for each one. Troop territory is the shipped NoDeploySize rect
    mechanic (``DeployRules``), read from the card table the ledger runs
    (``card_table_path``).
"""

from __future__ import annotations

import csv
import enum
import hashlib
import json
import os
from collections.abc import Sequence
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

import msgspec

# --------------------------------------------------------------------------
# Paths and data loading
# --------------------------------------------------------------------------

# The folder holding the sibling checkouts (RoyaleSim, RoyaleGym, RoyaleViser,
# RoyaleLearn side by side; README.md, "Install"). Since 2026-09-21 each is its own
# repo, so this is the workspace, not a repo root.
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
# The engine's data lives with the engine (the sibling RoyaleSim checkout's data/:
# calibration.json, raw/, derived/), never as a copy in this package.
DEFAULT_DATA_DIR = WORKSPACE_ROOT / "RoyaleSim" / "data"
DATA_DIR_ENV = "ROYALESIM_DATA_DIR"
#: The page with the install line that works (before PyPI it names a release page).
INSTALL_PAGE = "https://royalegym.github.io/RoyaleGym/install/"


def data_dir() -> Path:
    """RoyaleSim's ``data/`` directory (calibration.json, raw/, derived/).

    In order: ``ROYALESIM_DATA_DIR`` when set; the data the installed engine carries
    (``royalesim.data_dir()``, the pip-installed case); the sibling checkout,
    ``../RoyaleSim/data`` from this repo (the five repos cloned into one folder). Raises
    FileNotFoundError saying how to install the engine when none is a directory, so a
    missing engine is reported once here rather than as a bare path from every loader.
    """
    override = os.environ.get(DATA_DIR_ENV)
    if override:
        p = Path(override)
    else:
        p = _installed_engine_data() or DEFAULT_DATA_DIR
    if not p.is_dir():
        where = (
            f"{DATA_DIR_ENV}={override}" if override else f"{DEFAULT_DATA_DIR} (no {DATA_DIR_ENV})"
        )
        raise FileNotFoundError(
            f"RoyaleSim's data was not found at {where}. Install the engine, which carries "
            f"its own data, with the install line on {INSTALL_PAGE}. Working from source "
            f"instead: clone RoyaleSim next to this repo ({WORKSPACE_ROOT / 'RoyaleSim'}), or "
            f"set {DATA_DIR_ENV} to its data/ folder."
        )
    return p


def _installed_engine_data() -> Path | None:
    """The data folder the installed engine carries (``royalesim.data_dir()``), or None when
    there is no engine or it does not say. An installed engine's own data is the data it
    was built with, so the mask and the engine read the same rules."""
    try:
        import royalesim
    except ImportError:
        return None
    where = getattr(royalesim, "data_dir", None)
    if not callable(where):
        return None
    p = Path(where())
    return p if p.is_dir() else None


def require_data_file(p: Path, *commands: str, generated: bool = True) -> Path:
    """Return ``p``, or raise a FileNotFoundError that says how to produce it.

    A fresh clone has calibration.json and raw/, and nothing under derived/: those files
    are generated, and RoyaleSim does not track them. So the first thing every entry
    point here did on a fresh clone was raise a bare path and stop. A path is not an
    instruction, and it arrives at the exact moment the reader has nothing else to go
    on -- they have just run the first line of the README.

    One helper rather than a message per call site, because there were four of these and
    only one had been written. That one was not even reachable: ``Arena.load`` runs
    before it in both engines, so nobody ever saw the good message about cards.json.
    """
    if p.exists():
        return p
    how = "".join(f"\n    python {c}" for c in commands)
    why = (
        "It is generated, and the generated files are not in the repository."
        if generated
        else "It ships with the repository, so this usually means the data directory is wrong."
    )
    raise FileNotFoundError(
        f"{p} is absent. {why} In the sibling RoyaleSim checkout run:{how}\n"
        f"The README's Install section has every step in order, and the data has to be "
        f"extracted BEFORE the engine is built. "
        f"(data dir: {DATA_DIR_ENV} or {DEFAULT_DATA_DIR})"
    )


class Calibration:
    """Read-only view of data/calibration.json.

    Every physics constant the RL layer or the mock uses is looked up here by
    dotted key (``"time.TICK_MS"``). A missing key raises rather than defaulting,
    because a silent default is exactly the hardcoded number invariant 3 forbids.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw

    @classmethod
    def load(cls, path: Path | None = None) -> Calibration:
        p = path if path is not None else data_dir() / "calibration.json"
        require_data_file(p, "tools/extract_arena.py", generated=False)
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def entry(self, key: str) -> dict[str, Any]:
        section, name = key.split(".", 1)
        try:
            e = self.raw[section][name]
        except KeyError as exc:
            raise KeyError(f"calibration.json has no {key!r}") from exc
        if not isinstance(e, dict) or "value" not in e:
            raise KeyError(f"calibration.json entry {key!r} has no 'value'")
        return e

    def value(self, key: str) -> Any:
        return self.entry(key)["value"]

    def int(self, key: str) -> int:
        v = self.value(key)
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"calibration {key!r} is {v!r}, expected an integer")
        return v

    def bool(self, key: str) -> bool:
        v = self.value(key)
        if not isinstance(v, bool):
            raise TypeError(f"calibration {key!r} is {v!r}, expected a boolean")
        return v

    def status(self, key: str) -> str:
        return str(self.entry(key).get("status", "unknown"))

    def with_override(self, key: str, value: Any) -> Calibration:
        """A copy with one value replaced. Used by tests to prove a constant is read, not baked."""
        raw = json.loads(json.dumps(self.raw))
        section, name = key.split(".", 1)
        raw[section][name]["value"] = value
        return Calibration(raw)


def load_globals_csv(path: Path | None = None) -> dict[str, tuple[int | None, bool | None]]:
    """globals.csv as name -> (NumberValue, BooleanValue). Datamined, 2018 vintage."""
    p = path or data_dir() / "raw" / "retroroyale-2018" / "csv_logic" / "globals.csv"
    require_data_file(p, "tools/extract_globals.py", generated=False)
    out: dict[str, tuple[int | None, bool | None]] = {}
    with p.open(encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    for r in rows[2:]:
        if not r or not r[0].strip():
            continue
        num = int(r[1]) if len(r) > 1 and r[1].strip() else None
        b = r[2].strip().lower() == "true" if len(r) > 2 and r[2].strip() else None
        out[r[0].strip()] = (num, b)
    return out


# --------------------------------------------------------------------------
# Enumerations (plain ints on the wire so a Rust engine can return u8/i32)
# --------------------------------------------------------------------------

BLUE = 0
RED = 1
TEAMS = (BLUE, RED)
HAND_SIZE = 4
#: Ability BUTTONS per side for an engine that does not state its own count. An engine
#: that does states it as ``ability_button_count`` (RustEngine reads RoyaleSim's
#: ``ABILITY_BUTTONS``), and the parser, the observation and the wire all use that. Command
#: slot HAND_SIZE + k presses button k; x and y are not read. A side's buttons are its hero
#: entries (form 2 in ``MatchSetup.forms``) in deck order, then its champions in deck order.
ABILITY_BUTTONS = 2
DECK_SIZE = 8
EMPTY_CARD = -1


class Placement(enum.IntEnum):
    """How a card may be placed. Derived from which CSV the card lives in.

    TROOP     spells_characters.csv       outside every ALIVE enemy crown tower's
                                          NoDeploySize rect, off the river band, not
                                          water, not no-deploy, not on an enemy
                                          building's or tower's body. A tap on an own
                                          building, crown tower or live bottle is MOVED
                                          off it under the relocation arms
                                          (placement.TROOP_BUILDING_TAPS,
                                          TROOP_TOWER_TAPS, LIVE_BOTTLE_TAPS), so an own
                                          body does not refuse it; the own king's
                                          no-deploy block still does (see ``DeployRules``)
    BUILDING  spells_buildings.csv        own half only under
                                          placement.BUILDING_TERRITORY = own_half; under
                                          enemy_tower_no_deploy_rects the tap takes the
                                          TROOP rule with the river band closed, so an
                                          opened pocket takes it. Not water, not
                                          no-deploy, footprint may not overlap a building
                                          (the engine judges the box: ``DeployRules``)
    SPELL     spells_other.csv            anywhere strictly inside the arena
    ROLLING   spells_other.csv with       like TROOP but ignores building footprints
              SpellAsDeploy=true          (Log also ships CanPlaceOnBuildings=TRUE); under
                                          placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS =
                                          client16635_can_place_on_buildings not the
                                          no-deploy test either (``DeployRules``)
    SPELL_NOT_ON_WATER                    anywhere strictly inside the arena EXCEPT where
              spells_other.csv, a spell   the TROOP water test refuses (the point touches
              whose projectile spawns     a WATER half-cell, closed cells). No territory,
              characters (Goblin Barrel)  no no-deploy cells (the king block is a legal
                                          barrel target), no footprints. Only under
                                          calibration spells.SPAWNING_SPELL_WATER_RULE =
                                          refuse_touching_water; under "anywhere" such a
                                          card is a plain SPELL.
    TUNNEL    a card whose unit travels   anywhere strictly inside the arena that does not
              under ground to the tap     touch WATER, either side, the no-deploy strips and
              (the Miner, the Goblin      the bridges included; no enemy tower rects
              Drill)                      (placement.SPAWN_PATHFIND_TERRITORY =
                                          anywhere_but_water). Then the card's KIND's
                                          footprint rule: a troop (the Miner) is refused on
                                          an enemy building or tower, and is moved off its
                                          own building, crown tower or live bottle as a
                                          TROOP is; a building (the Goblin
                                          Drill) is judged by its building's footprint
                                          (``building_placement``). Needs ``card_kind``.
    MIRROR    the Mirror                  the tap is judged by the placement of the card it
                                          copies (match.MIRROR_PLACEMENT), which is the
                                          player's ``mirror_target``; nothing when that is
                                          -1. It costs what ``hand_costs`` says.
    The numbers are the Rust core's catalogue kind codes (py.rs ``kind_code``, from
    state.rs ``deploy_rule``, the engine's one definition of a card's deploy rule).
    """

    TROOP = 0
    BUILDING = 1
    SPELL = 2
    ROLLING = 3
    SPELL_NOT_ON_WATER = 4
    TUNNEL = 5
    MIRROR = 6


class SpellMotion(enum.IntEnum):
    """What a live spell object is doing (``SpellState.motion``; py.rs ``state_json``)."""

    FLIGHT = 0  # a projectile travelling to ``aim`` (Fireball, Arrows, Goblin Barrel)
    AIRBORNE = 1  # The Log before it lands and starts rolling
    ROLLING = 2  # The Log rolling toward ``aim`` (the roll's end point)
    AREA = 3  # an area effect sitting at its centre (Zap)
    PULSING = 4  # an area effect that hits every HitSpeed until its life runs out (Poison)
    # Three more that sit at their centre. The numbers are the engine's own codes.
    FUSE = 5  # a spell waiting out a fuse before it acts (the Rage bottle)
    STRIKES = 6  # an area that strikes chosen targets one after another (Lightning)
    SCHEDULED = 7  # an area that acts at scheduled points and times (the Graveyard)


class EntityKind(enum.IntEnum):
    """What a unit on the board is: a troop, a building, or a king or princess tower."""

    TROOP = 0
    BUILDING = 1
    KING_TOWER = 2
    PRINCESS_TOWER = 3


class TowerSlot(enum.IntEnum):
    """Tower identity in the OWNER's own frame."""

    KING = 0
    LEFT = 1
    RIGHT = 2


class DeployStatus(enum.IntEnum):
    """Why a deploy was accepted or rejected. 0 is the only success."""

    OK = 0
    BAD_TEAM = 1
    BAD_SLOT = 2
    EMPTY_SLOT = 3
    NOT_ENOUGH_ELIXIR = 4
    OUT_OF_ARENA = 5
    WATER = 6
    NO_DEPLOY = 7
    OUT_OF_TERRITORY = 8
    OCCUPIED = 9
    GAME_OVER = 10
    DUPLICATE_TEAM = 11
    # The battle's opening deploy lockout (`match.DEPLOY_LOCKOUT_TICKS`, 90 ticks as of
    # 2026-09-23): a command before it is refused. The VALUE is not the engine's reason
    # index -- that is 13 -- because `RustEngine` maps reasons to statuses BY NAME, and
    # these values are persisted in recorded traces, so they are appended rather than
    # renumbered. Added after a rebuild returned the reason with no exported name and
    # every consumer deploying before tick 90 died in `list index out of range`.
    TOO_EARLY = 12
    # A Mirror played before its owner has played a card it can copy. The engine's reason
    # index is 14. The member exists before any engine sends it, because RustEngine
    # refuses to construct against an engine exporting a reason name missing here.
    NOTHING_TO_MIRROR = 13
    # An ability button (HERO-SPEC, RoyaleSim's hero build): no living hero or champion
    # behind it; not ready (a champion on cooldown or mid-ability); a hero's or a champion's
    # one charge already used. The engine's reason indices are 15-17; these exist first for the
    # same reason as above.
    NO_HERO = 14
    ABILITY_NOT_READY = 15
    ABILITY_SPENT = 16
    # Under a command delay (RoyaleSim df69520, ``RustEngine(command_delay_ticks=)``): this card
    # or button already has an accepted command waiting to run. The engine's index is 18.
    CARD_PENDING = 17


class Winner(enum.IntEnum):
    """Who won a battle: NONE while it runs, then BLUE, RED or DRAW."""

    NONE = -1
    BLUE = 0
    RED = 1
    DRAW = 2


class ShuffleMode(enum.IntEnum):
    NONE = 0  # decks are used in the given order
    INDEPENDENT = 1  # each team shuffled from its own RNG stream
    MIRRORED = 2  # both teams get the same permutation (symmetry tests, self-play)


# --------------------------------------------------------------------------
# Wire structs
# --------------------------------------------------------------------------


class CardInfo(msgspec.Struct, frozen=True):
    card_id: int
    name: str
    elixir: int
    placement: int  # Placement
    count: int  # units summoned (0 for spells)
    radius: int  # collision radius of one summoned unit / building, subtiles (0 for spells)
    flying: bool
    hitpoints: int  # per unit, 0 for spells
    # Side of the square of TILES a building stands on, or None for a card that is not
    # a building and for an engine that states no footprint (MockEngine). Trailing and
    # defaulted, so a catalogue row without the column still builds a CardInfo.
    footprint_tiles: int | None = None
    # WHAT the card is, a name in CARD_KINDS ("TROOP", "BUILDING", "SPELL"), read from the
    # engine's ``card_kind`` column by name. ``placement`` says where a card may be played
    # and not what it is: the core gives a spell whose deploy rule is a troop's (Heal) a
    # troop's placement code. None from an engine without the column; ``card_is_spell``
    # then falls back to the placement.
    card_kind: str | None = None
    # Whether the card is a CHAMPION (one ability button whenever it is in a deck, no form
    # needed). The ladder allows one per deck, and ``random_deck`` deals by that rule. None
    # from an engine adapter that cannot say; RustEngine and MockEngine always say.
    champion: bool | None = None
    # The BASIC plays before each evolved play of the card's evolution (Evo Skeletons 2): the
    # same number as the 4th value of a side's own ``evo`` rows, so the enemy's evolution
    # charge can be counted from its plays. 0 for a card with no evolution; None from an engine
    # before the catalogue column (royalesim 0.1.8).
    evo_cycle: int | None = None


#: The engine's card kinds, by name (py.rs CARD_KINDS).
CARD_KINDS = ("TROOP", "BUILDING", "SPELL")


def card_is_spell(card: CardInfo) -> bool:
    """Is the card a SPELL (cast and gone, never a MatchSetup spawn)? By its kind where the
    engine states one, else by its placement, as every engine before the column did."""
    if card.card_kind is not None:
        return card.card_kind == "SPELL"
    return card.placement not in (Placement.TROOP, Placement.BUILDING, Placement.TUNNEL)


def slot_cost(player: PlayerState, slot: int, card: CardInfo) -> int:
    """What playing hand ``slot`` costs ``player`` right now, in elixir, or -1 when no
    play of it resolves: the engine's ``hand_costs`` where it states them, else the
    card's own elixir."""
    if len(player.hand_costs) == HAND_SIZE:
        return int(player.hand_costs[slot])
    return card.elixir


class AbilityRow(NamedTuple):
    """One ``PlayerState.abilities`` row by column. ``card_id`` is the button's base card
    and ``cooldown_ticks`` the ticks its cooldown has left: 0 when ready, and also 0 while a
    champion's ability runs, since the cooldown starts when it ends (``available`` is 0 then,
    so read the two together). An engine before the champion columns reads EMPTY_CARD (the
    viewer then names the button from the deck's hero entries) and -1, not reported."""

    available: int
    spent: int
    cost: int
    card_id: int = EMPTY_CARD
    cooldown_ticks: int = -1


def ability_row(row: Sequence[int]) -> AbilityRow:
    """``row`` by column: its first five, whatever an engine appends after them."""
    return AbilityRow(*map(int, row[:5]))


class DeployCommand(msgspec.Struct, frozen=True):
    team: int
    hand_slot: int
    x: int  # engine frame, subtiles
    y: int


class DeployResult(msgspec.Struct, frozen=True):
    """What an engine did with one command, and where.

    ``x`` and ``y`` are the ENGINE frame and are the RESOLVED position: the point the
    engine acted on for an accepted play. Under placement.TAP_SNAP that is the tap's tile
    centre, spells included; a troop tap on an own tower, building or live bottle is where
    it was moved to; a building is where it landed, an even box on a tile corner. Measured
    on RoyaleSim 0d0ccd6: a Knight, a Fireball or a Log tapped at (148500, 148500) reports
    (153000, 153000), a Tesla (144000, 144000), and a Knight tapped on its own princess
    tower at (63000, 117000) reports (63000, 81000). A single ground troop then STANDS one
    native unit off that point (formation.GROUND_DEPLOY_POINT: that Knight at (152982,
    153000)). For a REFUSED command they are the point the command asked for, so a penalty
    term can still say where the mask and the engine disagreed rather than only that they
    did.

    THEY USED TO BE THE COMMAND, ALWAYS. That was harmless until the engine began
    relocating a building whose box does not fit, and then it was not: measured over
    234 accepted Cannon taps at tile centres, half relocated and EVERY relocation moved
    a full tile or more, so anything reading this as a position was a tile or more wrong
    on half its building sample. There is no small-error tail. It retired a published
    placement-entropy figure that had been computed over a distribution with half the
    building mass in the wrong bin. The engine now returns the point it acted on rather
    than answering a second query, because a second query is a second answer that can
    disagree with the first.

    They are here because a reward function is handed the results and not the
    commands, so without them the archetypal shaping term for this game cannot be
    written at all: reward defending near your own tower, penalise dumping a tank in
    the enemy half, reward a spell that lands on a cluster. Diffing the entity lists
    is not a substitute -- a spell that resolves inside a tick never appears there,
    and a refused command leaves no trace at all.

    Trailing and defaulted, like ``EntityState``'s status timers, so an engine or a
    recorded trace written before they existed still decodes, with 0.
    IN THE ENGINE FRAME, so a term that scores position must put them through
    ``to_own`` first or it will reward Blue and punish Red for the same placement.
    """

    team: int
    hand_slot: int
    card_id: int  # EMPTY_CARD if the slot was bad
    status: int  # DeployStatus
    tick: int  # engine tick at which the command was evaluated
    x: int = 0  # ENGINE frame, subtiles, where the engine acted (see the class doc)
    y: int = 0


class EntityState(msgspec.Struct, frozen=True, array_like=True):
    uid: int  # unique for the whole battle, never reused
    team: int
    kind: int  # EntityKind
    card_id: int  # EMPTY_CARD for crown towers
    tower_slot: int  # TowerSlot for crown towers, -1 otherwise
    x: int
    y: int
    hp: int
    max_hp: int
    radius: int
    flying: bool
    deploy_ticks: int  # >0 while still deploying
    # Status timers, ticks remaining rounded up (py.rs ``state_json``). Trailing and
    # defaulted, so an engine that models no status effect (MockEngine) and a trace
    # recorded before status effects existed both decode with 0.
    stun_ticks: int = 0  # >0 while stunned (Zap): no move, no attack
    knockback_ticks: int = 0  # >0 while a knockback (slide or ladder) still moves the unit
    # The ground a building or crown tower stands on: (x0, y0, x1, y1), a CLOSED box in
    # engine-frame subtiles, as the engine reports it. None for a troop, and for every
    # entity of an engine that models no box (MockEngine: ``mock_engine.FOOTPRINT_MODEL``).
    # Trailing and defaulted like the timers, so a trace or an engine row without it
    # decodes with None. Never derived here: a box drawn or masked is the engine's own.
    footprint: tuple[int, int, int, int] | None = None
    # WHAT A UNIT IS DOING, for the viewer (asked for by the viser session, 2026-09-24):
    # who it attacks, where it faces, which part of an attack it is in, and what is on it.
    # Trailing and defaulted like everything above, so MockEngine, a RustEngine built
    # before sim exported these, and every trace recorded before them decode unchanged.
    #
    # THE ORDER HERE IS THE CONTRACT. This struct is array_like: state_json sends each
    # entity as a JSON ARRAY and it is decoded BY POSITION, so these must sit in exactly
    # sim's order. target_uid and attack_phase are adjacent ints, and a swap would raise
    # nothing -- a uid would be drawn as an attack phase. RustEngine compares this field
    # list against the engine's own ENTITY_FIELDS whenever the engine exports one.
    #
    # A DEFAULT HERE MEANS "THE ENGINE DID NOT SAY", which is why attack_phase defaults to
    # -1 and not to sim's 0. Sim's 0 means IDLE; defaulting to it would make an engine that
    # exports nothing look like every unit on the board is standing still.
    target_uid: int = -1  # uid of the entity it attacks; -1 for none, or a dead target
    attack_phase: int = -1  # sim: 0 idle, 1 windup, 2 cooldown/fire; -1 not reported
    facing: tuple[int, int] = (0, 0)  # a DIRECTION in engine-frame subtiles, any length
    shield: int = 0  # shield hp left; 0 for none
    buffs: tuple[tuple[str, int], ...] = ()  # (name, ms_left); names kept whole, "|" and all
    # D10 (2026-09-25): one int of bits, each set by the engine's own predicate, not a copy
    # of it. STATUS_UNDERGROUND: tunnelling now (untargetable, immune to every hit).
    # STATUS_INVISIBLE: invisible to enemies now (untargetable; area damage still lands).
    # STATUS_HIDDEN: a building hidden in the ground (the Tesla). STATUS_EVOLVED: an evolved
    # unit. STATUS_HERO: a hero unit. Then STATUS_CLONE, STATUS_WINDUP, STATUS_ABILITY_ACTIVE,
    # STATUS_CHARGED (royalesim 0.1.8) and STATUS_GROUNDED (0.1.20); higher bits reserved.
    # Which bits an engine sets: ``Engine.status_bits()``, where it says.
    # -1 means the engine did not report, so read it through ``status_of``, never raw.
    status_flags: int = -1
    # The unit's LEVEL, one scale across rarities, as the engine played it (asked for by
    # the sim session, 2026-09-28): a Mirror's copy reads its card's level plus one, a
    # Clone's copy the Clone's, a unit a card produced its parent's. So a unit that matches
    # no catalogue row by hitpoints can still be priced exactly. -1 means the engine did
    # not report: every engine before the column, and every MockEngine entity.
    level: int = -1
    # The uid of the unit this one RIDES (the Ram Rider's rider on its ram; the engine's
    # Battle.rider_states), asked for by the viser session so a viewer can draw a rider as a
    # rider. -1 for a unit that rides nothing, and for every engine before the column.
    mount_uid: int = -1
    # Four more, sent from royalesim 0.1.8 (2026-10-03), for the rule that the bot sees
    # what a human sees. -1 here is "the engine did not say" for each; the engine's own
    # "none" is 0 for charge and ability_ticks, and -1 for the landing point.
    # charge: a unit's build-up in permille (a charge run-up, a Sparky's load, an Inferno's
    # ramp), 0..1000. dest_x / dest_y: a tunneller's landing point, engine-frame subtiles,
    # fixed for each dig (set when it goes under, cleared when it surfaces; a Mighty Miner's
    # lane switch starts a second dig). ability_ticks: ticks left in an ability's windup or run.
    charge: int = -1
    dest_x: int = -1
    dest_y: int = -1
    ability_ticks: int = -1
    # The entity's OWN unit type (royalesim 0.1.17 on): an index into ``Engine.unit_types()``,
    # the game's characters row, where ``card_id`` is the card that PRODUCED it. The Witch's and
    # Tombstone's skeletons carry the one Skeleton index; a summon the data gives a row of its own
    # (the Graveyard's) keeps that row (``obs.SAME_UNIT_ALIASES`` can merge it). Towers carry
    # their own rows. -1: not said (MockEngine, an older engine).
    unit_type: int = -1
    # THE ENGINE'S EXTRA VALUES (``ENTITY_EXTRA_FIELDS``, royalesim 0.1.53 on), sent only when
    # asked (``RustEngine.set_entity_extras``), after the engine's own row: so they must stay
    # right after its last column, which ``check_field_order`` holds. -1 for each: not said
    # (not asked, MockEngine, an older engine). The engine's own "nothing" is 0, and 100 for
    # the two percents.
    # spawn_ms: a spawner's clock in ms (it spawns when the clock reaches 0), on a unit with a
    # spawner that has finished deploying. spawn_wave_left: the units its wave still has to
    # put down. dash_state: 0 none, 1 standing before a dash, 2 dashing. dash_ticks: standing,
    # the ticks until the dash starts; dashing with a fixed dash time (the Mega Knight's
    # jump), the ticks until its blow lands. speed_pct / hit_speed_pct: the percent the unit's
    # buffs make its walking speed and its attack clock (a charge is not a buff). jumping: 1
    # while the unit leaps the river. spawn_speed_pct (royalesim 0.1.71 on, -1 from an older
    # engine even when asked): the percent the unit's buffs make the step of its spawn and
    # payout clocks, as hit_speed_pct is for its attack clock: 130 under a Rage, 70 under an Ice
    # Wizard's slow, 0 under a -100 row; 100 whatever its buffs where the calibration's arm for
    # that clock reads none (economy.PRODUCTION_SPAWN_SPEED = tick_ms on an Elixir Collector).
    # The buffs alone: a stun that pauses the clock outright is ``stun_ticks``.
    spawn_ms: int = -1
    spawn_wave_left: int = -1
    dash_state: int = -1
    dash_ticks: int = -1
    speed_pct: int = -1
    hit_speed_pct: int = -1
    jumping: int = -1
    spawn_speed_pct: int = -1


#: The engine's extra unit values, in the order they trail ``EntityState.unit_type``
#: (``royalesim.ENTITY_EXTRA_FIELDS``, 0.1.53 on; ``spawn_speed_pct`` appended in 0.1.71). Off
#: unless asked for. An engine that sends fewer sends the first ones, in this order
#: (``rust_engine.check_field_order``), and the rest read -1. One that sends more (royalesim 0.1.73
#: on) adds them after these, and only ``EntityExtraState`` reads them.
ENTITY_EXTRA_FIELDS = (
    "spawn_ms", "spawn_wave_left", "dash_state", "dash_ticks", "speed_pct", "hit_speed_pct",
    "jumping", "spawn_speed_pct",
)


#: ``EntityState.status_flags`` bits. Read them through ``status_of``.
STATUS_UNDERGROUND = 1
STATUS_INVISIBLE = 2
#: An evolved form's unit, and a hero form's unit (RoyaleSim 244c893 on).
STATUS_EVOLVED = 8
STATUS_HERO = 16
STATUS_HIDDEN = 4
#: Four more from royalesim 0.1.8: a Clone's copy; an ability winding up; an ability running (an
#: Archer Queen's cloak, a Golden Knight's dash chain, a hero's running effect, ...); a unit
#: fully charged (the Prince family).
STATUS_CLONE = 32
STATUS_WINDUP = 64
STATUS_ABILITY_ACTIVE = 128
STATUS_CHARGED = 256
#: A flier held on the ground (a Vines catch): ``flying`` still says what the unit is, and this
#: bit says that for now it is on the ground, where ground attacks reach it (royalesim 0.1.20).
STATUS_GROUNDED = 512
#: The engine's names for its status bits: name ``k`` is bit ``1 << k`` (``royalesim.STATUS_BITS``
#: from 0.1.20). An engine that does not list a name does not set that bit.
STATUS_BIT_NAMES = (
    "underground", "invisible", "hidden", "evolved", "hero", "clone", "ability_windup",
    "ability_active", "charged", "grounded",
)


def in_the_air(entity: EntityState, grounded_said: bool) -> bool:
    """Whether ``entity`` is in the air NOW: a flier, and not held on the ground. With
    ``grounded_said`` False (an engine that does not set ``STATUS_GROUNDED``) a flier always
    counts as in the air, which is what every engine before 0.1.20 implied."""
    if not entity.flying:
        return False
    status = status_of(entity) if grounded_said else None
    return status is None or not status & STATUS_GROUNDED


def status_of(entity: EntityState) -> int | None:
    """``entity.status_flags``, or None when the engine did not report it.

    THE ONLY SAFE WAY TO READ THE BITS. The "not reported" default is -1, and in Python
    ``-1 & STATUS_UNDERGROUND`` is 1: a raw mask would read an engine that said nothing as
    every unit under ground, invisible and hidden at once.
    """
    return entity.status_flags if entity.status_flags >= 0 else None


class ProjectileState(msgspec.Struct, frozen=True, array_like=True):
    """A projectile in flight (Rust core ``combat.rs`` Projectile, via py.rs ``state_json``).

    ENGINE frame, subtiles. A projectile homes on ``target_uid``; when that target dies it
    keeps flying to ``aim``, the target's last known position, which is why both are here.
    Positional like EntityState, so the field ORDER is the contract with the engine and is
    checked against its PROJECTILE_FIELDS when the engine exports one.
    """

    team: int
    x: int
    y: int
    aim_x: int
    aim_y: int
    target_uid: int  # -1 once the target is gone; it then flies on to aim
    splash: int  # splash radius in subtiles; 0 = single-target (combat.rs Projectile.splash)
    firer_card_id: int  # catalogue id; FIRER_TOWER (-1) a crown tower; FIRER_UNKNOWN (-2)


#: ``ProjectileState.firer_card_id`` for a shot from a crown tower, and only for that: the
#: engine decides it from the firer's own card (RoyaleSim 7f16a00). Any other firer
#: carries the catalogue id of the card that put it on the board, so a unit summoned by
#: another card fires under its summoner's id (a Rascal Girl's shot names Rascals).
FIRER_TOWER = -1
#: ``ProjectileState.firer_card_id`` when the engine cannot name the card: the firing card
#: is not in this catalogue, or the projectile was restored from a snapshot older than the
#: field. Kept apart from FIRER_TOWER on purpose -- sim's words -- so that "unknown" never
#: reads as "a tower fired this".
FIRER_UNKNOWN = -2


class SpellState(msgspec.Struct, frozen=True, array_like=True):
    """A live spell object: cast and not yet finished (Rust core, py.rs ``state_json``).

    ENGINE frame, subtiles. ``aim`` is the landing point (FLIGHT, AIRBORNE), the roll's
    END point (ROLLING) or the centre itself (AREA, PULSING, FUSE). A spell that resolves inside the
    tick it materialises never appears here -- MockEngine's spells all do, so its
    ``BattleState.spells`` is always empty (mock_engine.py WHAT IT IS NOT).
    """

    team: int
    # Catalogue id of the card that made this object, its base card for a form: a cast spell,
    # or an effect a troop or building left (an evolution's areas and bombs, a death bomb, a
    # deploy blow, a hero ability).
    card_id: int
    motion: int  # SpellMotion
    x: int  # current centre
    y: int
    aim_x: int
    aim_y: int
    # FLIGHT: ticks before it starts moving; PULSING: ticks of life left; FUSE: ticks of
    # fuse left before it acts
    delay_ticks: int
    travelled: int  # ROLLING: subtiles rolled so far (0 otherwise)
    length: int  # ROLLING: total roll length in subtiles (0 otherwise)
    hits: int  # ROLLING: units hit so far (0 otherwise)
    # FLIGHT: ticks it has moved (0 while it waits out delay_ticks, and for other motions).
    # Trailing and defaulted: -1 from an engine before RoyaleSim 0.1.4, not reported.
    ticks_flown: int = -1
    # The object's LEVEL, one scale across rarities, as for ``EntityState.level``: a Mirror's
    # copy reads its card's level plus one. Asked for by the sim session (2026-11-04).
    # Trailing and defaulted: -1 from an engine that does not send it, not reported.
    level: int = -1
    # Which of ``card_id``'s records made the object, coded as ``PlayerState.forms`` with one
    # more: 0 basic, 1 evolution (an Evo Giant Snowball's capture roll, the Evo Firecracker's
    # fireworks), 2 hero (a hero ability's areas, a Hero Barbarian Barrel's roll), 3 an
    # evolution's decoy (the Evo Goblin Barrel's decoy barrel). So a row's (card_id, form) is
    # one of a deck's (card, form) pairs, or that pair's decoy. Trailing and defaulted: -1 from
    # an engine that does not send it, not reported (never 0, which is the basic card's).
    form: int = -1


class PlayerState(msgspec.Struct, frozen=True):
    team: int
    elixir_milli: int
    hand: list[int]  # HAND_SIZE card ids, EMPTY_CARD for an empty slot
    next_card: int
    crowns: int
    tower_hp: list[int]  # indexed by TowerSlot; 0 = destroyed
    tower_max_hp: list[int]
    king_active: bool
    # One row per ability button the side has, in button order: its heroes, then its
    # champion, up to the engine's count (``ability_button_count``; 3 from RoyaleSim 2245f9f,
    # where ABILITY_BUTTONS here, 2, is only the fallback). [available, spent,
    # cost], then card_id and cooldown_ticks from an engine with champions. Read a row
    # with ``ability_row``, never by unpacking it: an engine may append columns.
    # available 1 when the press would be taken but for the elixir (a living unit behind
    # it, off cooldown, not mid-ability); spent 1 once the unit's last charge is used, until
    # that copy dies: a hero's one, and a champion's (one use per deploy; the Golden Knight's
    # row says so from royalesim 0.1.68). The Boss Bandit has two: her first comes back 3 s
    # after its cast, and her row reads spent from her second press. Empty from an engine
    # without heroes or champions.
    abilities: list[list[int]] = []
    # [card_id, plays since its last evolved play, 1 when its next play is evolved, the basic
    # plays its evolution needs (RoyaleSim d925aa8 on)] per evolved deck card, in deck order.
    # Empty from an engine without evolutions.
    evo: list[list[int]] = []
    # What playing each hand slot costs right now, in elixir, -1 where no play resolves
    # (a Mirror with nothing to copy). A Mirror costs the card it copies plus its own.
    # Empty from an engine that does not say; the card's own elixir is then its price.
    hand_costs: list[int] = []
    # The catalogue id of the card a Mirror played now would copy (the side's last
    # accepted play that was not a Mirror), -1 when there is none.
    mirror_target: int = -1
    # Under a command delay (RoyaleSim df69520): the side's commands accepted and not run yet,
    # in the order they run, each [kind, what, x, y, ticks_left, cost]: kind 0 a play (what
    # the catalogue card id, x and y the tap), kind 1 a button press (what the command slot,
    # HAND_SIZE + button). ``elixir_milli`` changes only when a command runs, as the client's
    # does (measured on the live client). The hand does too under match.DELAYED_PLAY_HAND =
    # cycles_at_run; under client16635_cycles_at_touch (royalesim 0.1.60, the client's) a play's
    # card leaves the hand at its touch, the slot refilled at once. ``pending_cost`` is the
    # elixir the waiting commands have spoken for, which the engine subtracts when it accepts
    # another.
    # Empty and 0 with no delay, and from an engine before them.
    pending: list[list[int]] = []
    pending_cost: int = 0
    # The side's whole deck, its 8 catalogue ids, and each card's FORM parallel to it: 0 basic,
    # 1 evolution, 2 hero. A player knows its own eight from the first frame. Read the pair as a
    # set of (card, form): the order is the setup's, except that royalesim gives a side dealt
    # under ShuffleMode.MIRRORED in its shuffled order. Empty from an engine that does not say.
    # royalesim 0.1.9 sends both from the engine's own config; before it RustEngine fills them
    # from the setup it was reset with.
    deck: list[int] = []
    forms: list[int] = []


class BattleState(msgspec.Struct, frozen=True):
    tick: int
    tick_ms: int
    regular_ticks: int  # length of regulation time in ticks
    overtime_ticks: int  # length of overtime in ticks
    elixir_rate: int  # 1, 2 or 3 (the multiplier currently in force; 3 from RoyaleSim df69520)
    overtime: bool
    players: list[PlayerState]  # indexed by team
    entities: list[EntityState]  # includes crown towers
    game_over: bool
    winner: int  # Winner
    spells: list[SpellState] = []  # live spell objects, engine order (not seat-canonical)
    # Projectiles in flight. Keyed rather than positional (BattleState is a JSON object),
    # so this one is safe by name. Empty from an engine that exports none.
    projectiles: list[ProjectileState] = []


# THE FULL EXPORT (royalesim 0.1.73 on), asked for with ``RustEngine.set_state_extras``: every row
# the engine sends, with the values it adds after its own columns. Row types of their own, so a
# state nobody asked more of stays as small and as fast to read as before. A column's name and
# place are the engine's (``rust_engine.check_extra_layouts``); its docs say the same in full.
#
# WHOSE KNOWLEDGE: none of this depends on who reads it, and a player does not see all of it of the
# other side: its elixir, hand, draw queue, refill clock and buttons; where a tunneller will come
# up; the counters no mark on the unit shows (souls, quests, daggers, snipes, special and enchant
# counts, the spawn and payout clocks); an ability still waiting; the areas of a play not on the
# board yet. royalesim's docs/api.md has the list. A builder that must be fair leaves those out.
#
# "NOTHING" is 0 for a count, a clock, a code or a flag; -1 for a uid, an index or a point (0 is a
# real one); None for a name; () for a list. None in any OTHER column is "not said", which the
# engine never sends, a height apart (below): a row built by hand, or from a plain one. (-1 cannot
# say it here: a pulse that heals is a negative number.) A player's ``ability_uids`` and
# ``hand_plays`` say "nothing" with None, entry by entry.
# A CLOCK IN TICKS counts the tick its event falls on: 1 is the next tick. A clock in ms is the
# engine's own and falls by ``tick_ms`` on a tick that runs it, but ``next_unit_ms`` and
# ``payout_ms`` by ``spawn_speed_pct`` percent of that; ``attack_ms`` and ``king_wake_ms`` count up.
# A stun or a freeze stops the attack, spawn and payout clocks. The life, deploy, buff, grounded
# and parry clocks run on through it.
# A CODE indexes the engine's list of names: ``RustEngine.state_extra_codes``.
# A HEIGHT (``z``) is in the game's own units, 1000 to a tile and 0 on the ground, where every other
# length is in subtiles; ``vz`` is what it gains over the next tick. No rule of the battle reads it.
# It can be a little below 0: a knocked unit's last steps. A shot's, a spell's and an arrow's may be
# None on a card table older than client 16.635's, such as ``client15535``: those lack columns the
# height is worked out from.


class BuffRow(msgspec.Struct, frozen=True, array_like=True):
    """One buff of ``EntityExtraState.buff_rows``, beside the pair at the same place in
    ``EntityState.buffs``."""

    # The name of the one buff row it is, where ``buffs`` can give a '|' group: the card table's, or
    # the engine's own for a hold it makes itself. (The group's name in a battle loaded from a save
    # older than royalesim 0.1.73, until the buff is applied again.)
    row: str | None
    ms: int  # ms left; 0 for a buff with no clock
    pulse_ms: int  # ms to its next pulse; 0 when it does not pulse
    pulse: int  # the hitpoints that pulse takes off a troop, negative when it heals


class EntityExtraState(EntityState, frozen=True, array_like=True):
    """``EntityState`` with the engine's whole export (``RustEngine.set_state_extras``)."""

    life_ms: int | None = None  # until it is gone by its own clock alone, its deploy included
    attack_ms: int | None = None  # attack progress; a hit falls at each multiple of hit_speed_ms
    attack_load_ms: int | None = None  # the load timer, set to load_time_ms by every hit
    hit_speed_ms: int | None = None  # its record's HitSpeed now; buffs do not change it
    load_time_ms: int | None = None
    attack_step_ms: int | None = None  # what attack_ms gains on a tick it runs, buffs included
    hit_ticks: int | None = None  # until the swing under way hits or fires
    buff_rows: tuple[BuffRow, ...] | None = None  # one per entry of ``buffs``, in its order
    next_unit_ms: int | None = None  # to its next unit or wave, at spawn_speed_pct of the pace
    spawner_state: int | None = None  # code; a Goblin Hut's
    payout_ms: int | None = None  # to its next elixir payout, at spawn_speed_pct of the pace
    cast_ticks: int | None = None  # held by its own ability's cast (stun_ticks counts them too)
    effect_ticks: int | None = None  # until its pressed ability takes effect
    ability_phase: int | None = None  # code; where its ability's run is
    ability_phase_ticks: int | None = None  # until that phase ends, where a clock ends it
    ability_left: int | None = None  # dashes, blows, copies or units its run still has
    stage: int | None = None  # an Inferno's damage stage, from 1
    stage_left: int | None = None  # to the next stage: ms of attack_ms (Evo Inferno Dragon: hits)
    hide_state: int | None = None  # code; a Tesla's, an Evo Goblin Drill's
    hide_ms: int | None = None
    enchant_uid: int | None = None  # the Rune Giant that enchanted it, while it lives
    enchant_count: int | None = None  # attacks since it took the enchant
    enchant_next: int | None = None  # attacks to its next bonus; 1 is the next attack
    enchant_ms: int | None = None  # what the enchant has left once its giver is gone
    snipes_left: int | None = None  # an Evo Musketeer's
    grounded_ms: int | None = None  # a flier held on the ground, counted from the catch
    souls: int | None = None  # a Skeleton King's
    charges: int | None = None  # a Dagger Duchess's daggers in hand
    recharge_ms: int | None = None  # until her next one; runs only while she does not attack
    quest_count: int | None = None  # a Hero Mini P.E.K.K.A.'s bars, a Barbarian King's count
    quest_ms: int | None = None
    held_by_uid: int | None = None  # the cage, Fisherman or Barbarian King that holds it
    held_state: int | None = None  # code
    held_ticks: int | None = None  # until that state ends, where a clock ends it
    speed: int | None = None  # subtiles a tick it walks now, its buffs and its charge included
    deploy_total_ms: int | None = None  # its whole deploy time; 0 once deployed
    land_ticks: int | None = None  # until its leap, dash, throw or pull lands
    land_x: int | None = None  # where, engine frame; -1 where nothing fixes the point
    land_y: int | None = None
    taunted_by_uid: int | None = None
    taunt_ticks: int | None = None
    parry_ms: int | None = None  # until a Ronin's counter is ready
    special_ms: int | None = None  # a unit's own second clock (a net, a rocket, a pulse, a hook)
    special_count: int | None = None  # attacks to its special one; 1 is the next attack
    untargetable_ticks: int | None = None  # until an enemy may take it as a target at all
    z: int | None = None  # its height now: a flier's, and what a leap, throw or lift adds
    vz: int | None = None


class ProjectileExtraState(ProjectileState, frozen=True, array_like=True):
    """``ProjectileState`` with the engine's whole export (``RustEngine.set_state_extras``)."""

    # Its own id, 0 before it has one. Projectiles and spells share one numbering, apart from the
    # entities': the same number can be an entity's uid too. ``firer_uid`` and ``target_uid`` are
    # entities', ``parent_uid`` a projectile's.
    uid: int | None = None
    firer_uid: int | None = None  # the entity that fired it, kept after it is gone
    parent_uid: int | None = None  # the shot it was made from, 0 for none
    level: int | None = None
    kind: int | None = None  # code; the kind of flight
    damage: int | None = None  # to the unit it flies at, before that one's shield and armour
    unit_damage: int | None = None  # to each troop or building it hits
    crown_damage: int | None = None  # to each crown tower it hits
    reach: int | None = None  # a straight shot's, from its line, subtiles
    speed: int | None = None  # subtiles a tick
    ticks_flown: int | None = None
    ticks_left: int | None = None  # until it lands, or until a straight shot is gone
    exact: int | None = None  # 1: ticks_left is fixed. 0: it is to where its target stands now
    hops_left: int | None = None
    buff_row: str | None = None  # the buff it hangs; not said when ``buff_ms`` is None
    buff_ms: int | None = None
    z: int | None = None
    vz: int | None = None


class ArrowRow(msgspec.Struct, frozen=True, array_like=True):
    """One arrow of a volley in the air (``SpellExtraState.arrows``), engine frame."""

    x: int
    y: int
    aim_x: int
    aim_y: int
    ticks_left: int
    z: int | None
    vz: int | None


class SpellExtraState(SpellState, frozen=True, array_like=True):
    """``SpellState`` with the engine's whole export (``RustEngine.set_state_extras``)."""

    uid: int | None = None  # its own id, as ``ProjectileExtraState.uid``
    owner_uid: int | None = None  # the entity an area rides on
    left_ticks: int | None = None  # until the object is gone
    effect_ticks: int | None = None  # until it next does something
    radius: int | None = None  # its hit's, subtiles; 0 for a roll
    half_w: int | None = None  # a roll's box
    half_h: int | None = None
    damage: int | None = None  # one hit, to a troop or a building
    crown_damage: int | None = None  # one hit, to a crown tower
    pulse: int | None = None  # one pulse of the buff it hangs, negative when it heals
    hits_left: int | None = None  # strikes, units or arrows still to come
    buff_row: str | None = None  # the buff it hangs; not said when ``buff_ms`` is None
    buff_ms: int | None = None
    arrows: tuple[ArrowRow, ...] | None = None
    z: int | None = None
    vz: int | None = None


class AreaRow(msgspec.Struct, frozen=True, array_like=True):
    """Something on the board that is no entity, spell or projectile (``BattleExtraState.areas``):
    an area a unit runs, or what is coming down and has no body yet. Engine frame."""

    kind: int  # code
    owner_uid: int
    team: int
    card_id: int
    x: int
    y: int
    aim_x: int  # where it goes; its own point when it stands still
    aim_y: int
    radius: int
    half_w: int
    half_h: int
    left_ticks: int  # until it ends or lands
    becomes: int  # what stands there then, an index into ``unit_types()``; -1 for nothing
    count: int  # how many of them
    z: int
    vz: int


class ButtonWindow(msgspec.Struct, frozen=True, array_like=True):
    """When one ability button can be pressed (``PlayerExtraState.ability_windows``)."""

    opens_ticks: int  # until a press is taken, where a clock holds the button
    closes_ticks: int  # for which a press is still taken, where the button closes


class HandPlay(msgspec.Struct, frozen=True, array_like=True):
    """What a play of one hand slot puts down (``PlayerExtraState.hand_plays``)."""

    name: str  # the record's and not the catalogue card's: "Knight_hero"
    form: int  # 0 plain, 1 evolution, 2 hero


class PlayerExtraState(PlayerState, frozen=True):
    """``PlayerState`` with the engine's whole export (``RustEngine.set_state_extras``)."""

    queue: list[int] | None = None  # the draw queue, catalogue ids, next first
    # Per button, the uid of the unit behind it; None while no unit of it is on the board.
    ability_uids: list[int | None] | None = None
    # Per hand slot, what a play of it puts down; None where none resolves (an empty slot).
    hand_plays: list[HandPlay | None] | None = None
    # ms since the king's wake was triggered, counting up and on past it; -1 before that
    king_wake_ms: int | None = None
    refill_ms: int | None = None  # until an empty hand slot is refilled
    ability_windows: list[ButtonWindow] | None = None  # parallel to ``abilities``


class BattleExtraState(BattleState, frozen=True):
    """``BattleState`` with the engine's whole export (``RustEngine.set_state_extras``)."""

    players: list[PlayerExtraState]
    entities: list[EntityExtraState]
    spells: list[SpellExtraState] = []
    projectiles: list[ProjectileExtraState] = []
    tiebreak: int | None = None  # code; overtime has ended level
    areas: list[AreaRow] | None = None


# WHAT A STATE DOES NOT SAY. A program that builds states itself, such as a reader of a running
# game, may not read every field yet. It fills such a field with the field's default, as an engine
# without that field would, so every reader here (the mask, the observation builders, the rewards)
# sees what it always has. And it declares the field in the header of its stream or recording:
# ``UNREAD_FIELDS_KEY``, {a plain row type's name: [its field names]}, beside
# ``UNREAD_FIELDS_BY_KEY``, the reader and its version that wrote the list. Whoever must tell what
# was not read from a real value (a converter for a learner that takes None for it) reads the
# declaration, never the value: 0 ticks of stun, no buffs and a game not over are real values.
# Only the plain row types are declared. Every value an Extra row type adds is None when it is not
# said (the note above ``BuffRow``).
UNREAD_FIELDS_KEY = "unread_fields"
UNREAD_FIELDS_BY_KEY = "unread_fields_by"
#: The row types a declaration may name, by name.
DECLARED_TYPES: dict[str, type] = {
    t.__name__: t for t in (EntityState, ProjectileState, SpellState, PlayerState, BattleState)
}
#: For each plain field that has one, the value that means "did not say" and is never a real one:
#: what an engine before the field sends, and MockEngine. A field missing here has no such value,
#: so only a declaration can mark it unread. Left out on purpose: ``EntityState.mount_uid``,
#: ``target_uid`` and ``dest_x``/``dest_y`` (-1 is also a real "none"), and ``PlayerState.deck``
#: and ``forms`` (empty is also all a player knows of an opponent who has not played).
NOT_SAID: dict[str, dict[str, Any]] = {
    "EntityState": {
        "attack_phase": -1, "status_flags": -1, "level": -1, "charge": -1, "ability_ticks": -1,
        "unit_type": -1, **dict.fromkeys(ENTITY_EXTRA_FIELDS, -1),
    },
    "SpellState": {"ticks_flown": -1, "level": -1, "form": -1},
    "PlayerState": {"hand_costs": []},
}


def check_unread_fields(declaration: Any) -> dict[str, tuple[str, ...]]:
    """A declaration of unread fields (``UNREAD_FIELDS_KEY``) as {type name: field names}, or a
    ValueError naming what is wrong in it: a type that is not a plain row type, a field that type
    does not have, a field named twice. A field an Extra row type adds is refused by name: it says
    "not said" with None itself."""
    if not isinstance(declaration, dict):
        raise ValueError(f"{UNREAD_FIELDS_KEY} must map row type names to field names, not "
                         f"{type(declaration).__name__}")
    extra_types = {t.__name__: t for t in (EntityExtraState, ProjectileExtraState,
                                           SpellExtraState, PlayerExtraState, BattleExtraState)}
    out: dict[str, tuple[str, ...]] = {}
    for name, fields in declaration.items():
        if name in extra_types:
            raise ValueError(f"{UNREAD_FIELDS_KEY} names {name}: declare its plain fields under "
                             f"{name.replace('Extra', '')}; what it adds is None when not said")
        row = DECLARED_TYPES.get(name)
        if row is None:
            raise ValueError(f"{UNREAD_FIELDS_KEY} names {name!r}, which is not one of "
                             f"{sorted(DECLARED_TYPES)}")
        if isinstance(fields, str) or not isinstance(fields, (list, tuple)):
            raise ValueError(f"{UNREAD_FIELDS_KEY}[{name!r}] must be a list of field names")
        own = set(row.__struct_fields__)
        added = set(extra_types[name.replace("State", "ExtraState")].__struct_fields__) - own
        for f in fields:
            if f in added:
                raise ValueError(f"{UNREAD_FIELDS_KEY}[{name!r}] names {f!r}, a value only the "
                                 "whole export has: it is None when not said, not declared")
            if f not in own:
                raise ValueError(f"{UNREAD_FIELDS_KEY}[{name!r}] names {f!r}, which {name} does "
                                 "not have")
        if len(set(fields)) != len(fields):
            raise ValueError(f"{UNREAD_FIELDS_KEY}[{name!r}] names a field twice: {list(fields)}")
        out[name] = tuple(fields)
    return out


def plain_rows(rows: list[Any], row_type: type) -> list[Any]:
    """``rows`` as ``row_type`` rows, whatever an extra row type adds dropped. The list itself when
    they already are: two structs of different types never compare equal, and a trace holds the
    plain ones."""
    if all(type(r) is row_type for r in rows):
        return list(rows)
    return msgspec.convert(msgspec.to_builtins(rows), list[row_type])  # type: ignore[valid-type]


class SpawnSpec(msgspec.Struct, frozen=True):
    """A unit or building placed on the board at reset, bypassing hand and elixir.

    Deploy zones (territory, no-deploy, footprints) do NOT apply: a state mutator
    may put a troop anywhere a unit could stand. What does apply is one POSITION
    rule and one HP rule, ``spawn_violation``, and EVERY engine must refuse a spec
    that breaks either with ``ValueError`` naming the reason. See that function.

    THE ORDER OF ``MatchSetup.spawns`` DOES NOT MATTER. An engine spawns the specs
    in the canonical order ``spawn_order_key`` -- per team, own-frame y, then
    own-frame x, then card, then resolved hp -- so every per-team spawn ordinal
    (Rust ``team_seq``, MockEngine ``_Ent.seq``), which both engines use as the last
    word in tie-breaks, names the same own-frame unit for both seats. Specs with
    equal keys are identical units, so their relative order cannot be observed.
    The canonical order is not decoration. With list order as a hidden tie-break
    input, a rotation-mirrored setup whose Red specs are listed in reverse desyncs
    the two engines within a few ticks (stacked Knights of different hp).
    """

    team: int
    card_id: int
    x: int
    y: int
    hp: int = -1  # -1 = full; otherwise 1 <= hp <= the card's CardInfo.hitpoints


class MatchSetup(msgspec.Struct, frozen=True):
    """Everything needed to start a battle. StateMutators produce these.

    WHAT IS REFUSED, WHAT IS CLAMPED (``setup_violation`` is the rule; every engine
    raises ``ValueError`` with its reason and LEAVES THE RUNNING BATTLE UNTOUCHED):
      decks          exactly two lists of DECK_SIZE catalogue ids -- refused otherwise.
      shuffle        a ShuffleMode value (0, 1, 2) -- refused otherwise (Rust
                     "unknown shuffle mode 7").
      start_tick     0 <= start_tick <= 2**32 - 1 (the Rust core's u32) -- refused
                     otherwise; -1 is refused, not clamped.
      elixir_milli   None, or exactly two integers fitting i64 -- a list of any other
                     length is refused (``[]`` is NOT "no override"). Each value is
                     CLAMPED to [0, MAX_MANA * 1000]: -1 starts at 0, 99999 at the cap.
      tower_hp       None, or [team][3] integers fitting i32 -- refused otherwise. A
                     princess hp <= 0 starts destroyed; a king hp <= 0 is refused. A
                     positive hp above the tower's max is accepted by both engines.
      spawns         ``spawn_violation`` per spec; list order irrelevant (SpawnSpec).
      levels         None, or [blue, red], each empty or DECK_SIZE integers fitting i32 --
                     refused otherwise. Which levels a card has is the engine's to refuse.
      tower_levels   None, or [blue, red] integers fitting i32 -- refused otherwise.
    Measured against the Rust core. ``RustEngine.reset`` runs ``validate_setup``
    before the core or the adapter touches anything, so an out-of-range integer never
    reaches PyO3: both engines refuse with this rule's ValueError and text
    (tests/test_parity_hardening.py, with an adapter plant).
    ``crowns_from_destroyed_towers=False`` is a documented RustEngine
    NotImplementedError, not a rule. When one setup breaks several rules the FIRST
    reason named may differ between engines; whether it is refused does not.
    """

    decks: list[list[int]]  # [blue 8 ids, red 8 ids]
    shuffle: int = ShuffleMode.INDEPENDENT
    start_tick: int = 0  # start mid-game on the clock
    elixir_milli: list[int] | None = None  # override starting elixir per team
    tower_hp: list[list[int]] | None = None  # [team][TowerSlot]; 0 = start destroyed
    spawns: list[SpawnSpec] = []
    crowns_from_destroyed_towers: bool = True
    # Each deck entry's FORM, [blue 8, red 8] parallel to ``decks``: 0 the card itself,
    # 1 its evolution, 2 its hero (an ability button). None plays every card as itself.
    forms: list[list[int]] | None = None
    # Each side's card LEVELS, [blue, red]: each empty (the engine's ``card_level`` for every
    # card) or one unified level per deck card, parallel to ``decks``. A real deck's cards each
    # have their own. ``tower_levels``: [blue, red], each side's crown towers. None plays both
    # sides at the engine's levels. Engines without levels refuse any (RoyaleSim 0.1.7 on).
    levels: list[list[int]] | None = None
    tower_levels: list[int] | None = None


# --------------------------------------------------------------------------
# Arena geometry (integers only, derived from data/derived/arena.json)
# --------------------------------------------------------------------------

# Bits of the shipped tilemap. Duplicated from ../RoyaleSim/tools/extract_arena.py on
# purpose:
# Arena.load() asserts they match the "bits" block written into arena.json, so a
# drift between the two fails loudly instead of silently misreading water.
BIT_LANE_LEFT = 1
BIT_LANE_RIGHT = 2
BIT_NO_DEPLOY = 16
BIT_WATER = 32


class Arena(msgspec.Struct, frozen=True):
    subtile: int  # subtiles per tile
    half: int  # half-cells per tile (2)
    tiles_x: int
    tiles_y: int
    grid: list[list[int]]  # [hy][hx] bitmask, hy in [0, tiles_y*half)
    water_half_rows: tuple[int, int]  # inclusive
    bridges_half_cols: list[tuple[int, int]]  # inclusive, sorted by x
    king_centers: list[tuple[int, int]]  # [team] engine-frame subtiles
    princess_centers: list[list[tuple[int, int]]]  # [team][slot-1] engine frame
    princess_center_status: str
    # [team] each king block's NO_DEPLOY rect, engine frame (x0, y0, x1, y1), from
    # arena.json's half-cells exactly as the core builds it. Closed under
    # placement.TROOP_TOWER_TAPS = closed_block; HALF-OPEN, [x0, x1) x [y0, y1), under its
    # shipped client16402_half_open_relocate. Trailing and defaulted, so an Arena built by
    # hand without it still constructs.
    king_blocks: list[tuple[int, int, int, int]] = []

    @property
    def width(self) -> int:
        return self.tiles_x * self.subtile

    @property
    def height(self) -> int:
        return self.tiles_y * self.subtile

    @property
    def half_size(self) -> int:
        return self.subtile // self.half

    @property
    def hx(self) -> int:
        return self.tiles_x * self.half

    @property
    def hy(self) -> int:
        return self.tiles_y * self.half

    def bridge_centers_x(self) -> list[int]:
        h = self.half_size
        return [(a + b + 1) * h // 2 for a, b in self.bridges_half_cols]

    @classmethod
    def load(cls, calibration: Calibration, path: Path | None = None) -> Arena:
        p = path or data_dir() / "derived" / "arena.json"
        # THE FIRST file every entry point touches, so this is the message a fresh
        # clone actually gets -- ahead of the cards.json one, which nobody reached.
        require_data_file(p, "tools/extract_arena.py")
        a = json.loads(p.read_text(encoding="utf-8"))
        expected_bits = {
            "LANE_LEFT": BIT_LANE_LEFT,
            "LANE_RIGHT": BIT_LANE_RIGHT,
            "NO_DEPLOY": BIT_NO_DEPLOY,
            "WATER": BIT_WATER,
        }
        if a["bits"] != expected_bits:
            raise ValueError(f"arena.json bits {a['bits']} != protocol bits {expected_bits}")
        subtile = calibration.int("representation.SUBTILE_PER_TILE")
        half = int(a["half_tiles_per_tile"])
        if subtile % (2 * half) != 0:
            # Half-cell centres must be integer subtiles, or the half-tile action
            # parser would need rounding.
            raise ValueError("SUBTILE_PER_TILE must be divisible by 2*half")
        tiles_x, tiles_y = (int(v) for v in a["tiles"])
        hs = subtile // half
        kings = sorted(a["king_blocks"], key=lambda k: k["half_rows"][0])
        if len(kings) != 2:
            raise ValueError("arena.json must have exactly two king blocks")
        king_centers = [
            (
                (k["half_cols"][0] + k["half_cols"][1] + 1) * hs // 2,
                (k["half_rows"][0] + k["half_rows"][1] + 1) * hs // 2,
            )
            for k in kings
        ]
        bridges = sorted((int(b["half_cols"][0]), int(b["half_cols"][1])) for b in a["bridges"])
        width, height = tiles_x * subtile, tiles_y * subtile
        bridge_x = [(lo + hi + 1) * hs // 2 for lo, hi in bridges]
        if PRINCESS_CENTRES_KEY in a:
            blue, red = princess_centres_from_arena(a[PRINCESS_CENTRES_KEY], width, height)
            princess_status = f"arena.json {PRINCESS_CENTRES_KEY}"
        else:
            # FALLBACK until arena.json carries the centres. The static map has no
            # princess towers (calibration.json: "Princess towers are NOT in the static
            # map at all"), so x is taken as the bridge centre line (a hypothesis: they
            # visibly line up in the client) and y as the community-quoted 6.5 tiles
            # from the back edge, a GUESS. RustEngine checks these against the engine's
            # own tower positions and refuses to start on any difference.
            princess_y_own = MOCK_PRINCESS_CENTER_Y_HALF_CELLS * hs
            left_x, right_x = bridge_x[0], bridge_x[-1]
            blue = [(left_x, princess_y_own), (right_x, princess_y_own)]
            # Red's own-left is the engine-right tower, by the 180-degree rotation.
            red = [
                (width - left_x, height - princess_y_own),
                (width - right_x, height - princess_y_own),
            ]
            princess_status = "guess: x = bridge centre (hypothesis), y = 6.5 tiles (community)"
        return cls(
            subtile=subtile,
            half=half,
            tiles_x=tiles_x,
            tiles_y=tiles_y,
            grid=[list(map(int, row)) for row in a["grid"]],
            water_half_rows=(int(a["water_half_rows"][0]), int(a["water_half_rows"][1])),
            bridges_half_cols=bridges,
            king_centers=king_centers,
            princess_centers=[blue, red],
            princess_center_status=princess_status,
            king_blocks=[
                (
                    k["half_cols"][0] * hs,
                    k["half_rows"][0] * hs,
                    (k["half_cols"][1] + 1) * hs,
                    (k["half_rows"][1] + 1) * hs,
                )
                for k in kings
            ],
        )


# 6.5 tiles expressed in half-cells so no float is needed. The fallback in Arena.load,
# used only while arena.json has no PRINCESS_CENTRES_KEY.
MOCK_PRINCESS_CENTER_Y_HALF_CELLS = 13

# arena.json's princess tower centres, when the file carries them:
#
#     "princess_tower_centres": [[[x, y], [x, y]], [[x, y], [x, y]]]
#
# indexed [team][tower], team 0 = Blue (defends low y) and 1 = Red. Each centre is an
# integer [x, y] in engine-frame SUBTILES, the frame and unit of
# ``royalesim.Battle.tower_positions()``. The order of a team's two towers is free:
# they are named by their own-frame x, so Red's own-left is found, not assumed. The
# engine's own order (low engine x first, as ``tower_positions()[team][1:]``) is the
# natural one to write.
PRINCESS_CENTRES_KEY = "princess_tower_centres"


def princess_centres_from_arena(
    raw: Any, width: int, height: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(Blue, Red) princess centres, each [own-left, own-right], from arena.json.

    Refuses anything that is not two teams of two integer points strictly inside the
    arena and on the owner's half, because a centre that is quietly wrong moves every
    tower the mask and both engines draw.
    """
    where = f"arena.json {PRINCESS_CENTRES_KEY}"
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"{where} must hold two teams, [Blue, Red]: {raw!r}")
    named = []
    for team, towers in enumerate(raw):
        if not isinstance(towers, list) or len(towers) != 2:
            raise ValueError(f"{where}[{team}] must hold two towers: {towers!r}")
        points = []
        for point in towers:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in point)
            ):
                raise ValueError(f"{where}[{team}]: {point!r} is not an integer [x, y]")
            x, y = point
            own_half = 2 * y < height if team == BLUE else 2 * y > height
            if not (0 < x < width and 0 < y < height and own_half):
                raise ValueError(
                    f"{where}[{team}]: {point!r} is not inside the {width} x {height} "
                    f"arena on team {team}'s own half"
                )
            points.append((x, y))
        # Own-frame x is x for Blue and W - x for Red (the 180-degree rotation).
        own_x = [x if team == BLUE else width - x for x, _ in points]
        if own_x[0] == own_x[1]:
            raise ValueError(f"{where}[{team}]: both towers share x, so neither is the left")
        named.append(points if own_x[0] < own_x[1] else points[::-1])
    return named[0], named[1]


#: arena.TERRITORY_MODEL arms the mask implements. Both judge a troop by the alive enemy
#: towers' NoDeploySize rects and the water. The first also closes the whole river band to
#: troops; under the second (royalesim 0.1.21) the band has no rule of its own, so a bridge
#: whose lane's enemy princess has fallen takes a troop, and the rest of the river is water.
CLOSED_RIVER_BAND = "enemy_tower_no_deploy_rects"
OPEN_BRIDGE = "enemy_tower_no_deploy_rects_open_bridge"
TERRITORY_MODELS = (CLOSED_RIVER_BAND, OPEN_BRIDGE)
#: What an engine does with a building tap whose point is legal but whose box does not fit.
ILLEGAL_BUILDING_TAP = ("refuse", "relocate_first_fitting_ring")
#: placement.BUILDING_TERRITORY arms (royalesim 0.1.54). Under the first a building goes on its
#: own half only. Under the second (clients 16.402 and 16.635) a building's tap takes the troops'
#: rule with the river band closed, whatever arena.TERRITORY_MODEL says: the point must lie off
#: the river band and outside every alive enemy crown tower's NoDeploySize rect, so an opened
#: pocket past the far bank takes one once that lane's princess has fallen. The engine also
#: refuses or moves a BOX that overlaps an alive enemy rect (arena.rs box_zone_rects); the mask
#: asks the engine where a building lands (``GridActionParser.buildable``), as for every box rule.
OWN_HALF_BUILDINGS = "own_half"
BUILDINGS_IN_TROOP_RECTS = "enemy_tower_no_deploy_rects"
BUILDING_TERRITORY = (OWN_HALF_BUILDINGS, BUILDINGS_IN_TROOP_RECTS)
#: placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS arms (royalesim 0.1.55). Under the first a tap that
#: touches a NO_DEPLOY cell is refused for every card. Under the second (client 16.635) a ROLLING
#: card, placement code 3 (a spell placed as a deploy that may stand on buildings: the Log, the
#: Barbarian Barrel, the Royal Delivery and their hero forms), skips that test; out of the arena,
#: water and its territory (the river band, the alive enemy crown towers' rects) still refuse it.
#: The Heal, a spell with a troop's placement, and every troop keep the test. royalesim 0.1.72 ships
#: the second arm and plays it on the card tables of client 16.635 and newer; on an older table it
#: refuses, and ``RustEngine``'s rules then say "refuse" whatever the ledger does.
NO_DEPLOY_REFUSED = "refuse"
ROLLING_SKIPS_NO_DEPLOY = "client16635_can_place_on_buildings"
SPELL_AS_DEPLOY_NO_DEPLOY_CELLS = (NO_DEPLOY_REFUSED, ROLLING_SKIPS_NO_DEPLOY)
#: placement.TAP_REFUSAL arms the mask implements (a royalesim setting since 0.1.61). Under
#: "touched_cells" a troop or building tap is judged by every half-cell it touches and by its
#: territory, the rule above. The engine's "client16635_own_cell" (client 16.635) refuses a tap
#: only on its own water or no-deploy half-cell and moves every other illegal one; the mask does
#: not implement it, so a ledger at it is refused here and an override of it by RustEngine.
TOUCHED_CELLS = "touched_cells"
TAP_REFUSAL = (TOUCHED_CELLS,)
#: placement.ILLEGAL_TROOP_TAP arms. Under the moving arm, "client16635_nearest_legal_tile" (client
#: 16.635, RoyaleGym's own arm since 0.1.32, ``rust_engine.GYM_ARMS``), the engine accepts a TROOP
#: card (by kind) tapped out of its territory at the legal tile centre nearest the tap. It moves
#: exactly the taps refused out of territory, and the mask keeps refusing those
#: (``action.mask_disagreements``), so the mask is the same under both arms. (Client 15.535.29's
#: column clamp left with that client in royalesim 0.1.62.)
NEAREST_LEGAL_TILE = "client16635_nearest_legal_tile"
ILLEGAL_TROOP_TAP = ("refuse", NEAREST_LEGAL_TILE)
#: placement.ENEMY_BUILDING_TAPS arms. A moving arm moves a troop tap off an ENEMY building's box
#: by the ring search, as off an own one (state.rs relocate_off_own_crown_tower, read only when a
#: tower or building relocation runs), and anchors every building's box on the grid: the half-tile
#: arm at the point rounded down to the half-tile, the tile arm with its low corner on the tile
#: grid (state.rs building_box). The mask reads each box from the state (``EntityState.footprint``).
ENEMY_BUILDING_TAPS = ("ignored", "client15535_half_tile_box_ring", "client15535_tile_box_ring")
#: spells.ILLEGAL_SPELL_TAP arms. Under the clamp the engine accepts a spell judged in troop
#: territory (the Log, the Barbarian Barrel, the Royal Delivery, the Heal) tapped out of that
#: territory or on water, moved back along its tile column to the first legal tile; the mask
#: keeps refusing such taps (``action.mask_disagreements``).
ILLEGAL_SPELL_TAP = ("refuse", "client16402_clamp_to_legal_edge")
#: placement.TROOP_TOWER_TAPS arms the mask implements. The second, measured on client
#: 16.402: a troop may touch its own king block from the block's open (max) edges, the block
#: being half-open in the ARENA's frame, and a troop tap whose tile overlaps an alive OWN
#: crown tower's placement box is moved off it by the engine, so the tap is legal.
HALF_OPEN_RELOCATE = "client16402_half_open_relocate"
TROOP_TOWER_TAPS = ("closed_block", HALF_OPEN_RELOCATE)
#: placement.SNAP_EVEN_CORNER: the frame a tap is floored in to its one-tile box before the
#: half-open arm moves it off an own crown tower. At every point the mask asks about (tile
#: and half-tile centres, never on a tile edge) the two pick the same tile.
SNAP_EVEN_CORNER = ("placer_frame", "absolute")
#: placement.TAP_SNAP: where the core judges a troop's body under the half-open arm. At the
#: tap, or at the centre of the tile the tap is in (arena frame). The one-unit offset a
#: single ground troop then stands at (formation.GROUND_DEPLOY_POINT) comes after the verdict.
TILE_CENTRE_SNAP = "client16402_tile_centre"
TAP_SNAP = ("none", TILE_CENTRE_SNAP)
#: placement.TROOP_BUILDING_TAPS: a troop tap on an alive OWN building's box is laid where
#: tapped (and refused on the building's body), or moved off it as off an own crown tower.
AS_TOWER_TAP = "as_tower_tap"
TROOP_BUILDING_TAPS = ("not_relocated", AS_TOWER_TAP)
#: placement.SPELL_AS_DEPLOY_TAPS: a spell placed as a troop that may not stand on a building
#: (the Heal) keeps its point, or takes every relocation a troop tap takes.
TROOP_RELOCATION = "troop_relocation"
SPELL_AS_DEPLOY_TAPS = ("spell_point", TROOP_RELOCATION)
#: placement.LIVE_BOTTLE_TAPS: a troop tap on the tile of an own live bottle (a Rage cast
#: standing out its fuse) is laid where tapped, or moved off it.
BOTTLE_RELOCATE = "client16402_relocate"
LIVE_BOTTLE_TAPS = ("not_blocked", BOTTLE_RELOCATE)
KING_TOWER_NAME = "KingTower"
PRINCESS_TOWER_NAME = "PrincessTower"


#: Each card table the engine runs, by its calibration ``cards.CARD_TABLE`` arm: the stem of
#: the table's ``version``, its file under data/derived/ (what a build from a RoyaleSim checkout
#: reads, and what this package reads under ``data_dir()``), and the royalesim constant holding
#: the copy compiled into a wheel (None: a wheel carries none). RoyaleSim's card.rs
#: ``CardDb::table_text``. The whole version is the stem, a dot and a revision RoyaleSim moves
#: whenever the table's numbers do (``cards-172612006.2``): it is the table's own "version", which
#: ``royalesim.Battle.card_table()`` reports, so it is read there and never typed in here.
#: client15535's file, cards.json, is whatever table a checkout extracted into it (the 2018 one,
#: ``cards-2018``, on a public clone's 2018 CI row).
CARD_TABLES: dict[str, tuple[str, str, str | None]] = {
    "client15535": ("cards-15535", "cards.json", "EMBEDDED_CARDS_JSON"),
    "client160402017": ("cards-160402017", "cards-160402017.json", None),
    "client160635007_20261103": (
        "cards-160635007-20261103",
        "cards-160635007-20261103.json",
        "EMBEDDED_CARDS_160635007_20261103_JSON",
    ),
    "client172612006": ("cards-172612006", "cards-172612006.json", "EMBEDDED_CARDS_172612006_JSON"),
    # Season 90: the 17.456 client's tables as live at the 2026-12-07 season switch, with the
    # Evo Archer Queen, a dated arm beside the 17.456 one (royalesim 0.1.68,
    # ``client_overrides("17.456-20261207")``).
    "client172612006_20261207": (
        "cards-172612006-20261207",
        "cards-172612006-20261207.json",
        "EMBEDDED_CARDS_172612006_20261207_JSON",
    ),
}


def card_table_arm(calibration: Calibration | None = None) -> str:
    """The ``cards.CARD_TABLE`` arm ``calibration`` runs (the ledger under ``data_dir()`` when
    None); "client15535", the table before the key, for a ledger without it."""
    cal = calibration if calibration is not None else Calibration.load()
    entry = cal.raw.get("cards", {}).get("CARD_TABLE")
    return str(entry["value"]) if isinstance(entry, dict) and "value" in entry else "client15535"


def card_table_path(arm: str | None = None, root: Path | None = None) -> Path:
    """The file of card table ``arm`` (the ledger's when None) under ``root``/derived
    (``data_dir()`` by default): cards.json for an arm this package does not know."""
    name = CARD_TABLES.get(arm if arm is not None else card_table_arm(), ("", "cards.json"))[1]
    return (root if root is not None else data_dir()) / "derived" / name


def load_tower_no_deploy_sizes(path: Path | None = None) -> dict[str, tuple[int, int]]:
    """``towers[].no_deploy_size_tiles`` from the ledger's card table, by tower name
    (``card_table_path``; every table states the same two sizes).

    Reads ONE field of the derived card data, not the cards (MockEngine reads its
    stats from the raw CSVs; the Rust engine owns the card loader, card.rs). The
    numbers are never typed into Python: a regenerated cards.json moves the mask,
    MockEngine and the Rust engine together, with no rebuild, because the engine
    reads the file each time one is constructed. It reads the copy in the RoyaleSim
    checkout it was built in, which ``ROYALESIM_DATA_DIR`` does not move, so
    RustEngine refuses to start if the engine's rects differ from these
    (the family's data gate: stop copying constants -- parse them).
    """
    p = path or card_table_path()
    # --vintage 2018 is not optional on a public clone: without it the extractor
    # wants a client asset pack that is not redistributed, and fails.
    require_data_file(
        p,
        "tools/extract_cards.py --vintage 2018",
        "tools/extract_cards.py --vintage 2018 --out data/derived/cards.json",
    )
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, tuple[int, int]] = {}
    for t in raw.get("towers", []):
        size = t.get("no_deploy_size_tiles")
        if size is not None:
            w, h = (int(v) for v in size)
            out[str(t["name"])] = (w, h)
    for name in (KING_TOWER_NAME, PRINCESS_TOWER_NAME):
        if name not in out:
            raise KeyError(
                f"cards.json tower {name!r} has no no_deploy_size_tiles; troop territory cannot "
                f"be decided. Regenerate it: ../RoyaleSim/tools/extract_cards.py --vintage 2018 "
                f"--out data/derived/cards.json"
            )
    return out


# FNV-1a 64: offset basis and prime.
FNV1A64_OFFSET = 0xCBF29CE484222325
FNV1A64_PRIME = 0x100000001B3


def fnv1a64(data: bytes) -> str:
    """FNV-1a 64 of ``data`` as 16 lowercase hex digits.

    The hash RoyaleSim stamps a card table with (``cards_json_fnv1a64`` in its replay
    fixtures, tools/make_replay_fixture.py), so a stamp taken here compares with one
    taken there as a plain string. Pure Python, about 0.3 s per MB, so callers hash a
    file once and keep the answer.
    """
    h = FNV1A64_OFFSET
    prime = FNV1A64_PRIME
    for byte in data:
        h = ((h ^ byte) * prime) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{h:016x}"


def derived_cards_vintage(path: Path | None = None) -> str:
    """``provenance.vintage`` of a card table file, the ledger's (``card_table_path``) when
    ``path`` is None, or "unknown".

    The card table is GENERATED from a client asset pack, and WHICH pack is a
    property of the machine rather than of the repository: only the oldest one is
    tracked, and the generator defaults to a newer pack when a checkout happens to
    have it. So two catalogues built by the same tools on two machines can differ,
    and this is the field that says which one is in front of you.
    """
    p = path or card_table_path()
    if not p.exists():
        return "unknown"
    raw = json.loads(p.read_text(encoding="utf-8"))
    provenance = raw.get("provenance")
    if not isinstance(provenance, dict):
        return "unknown"
    return str(provenance.get("vintage", "unknown"))


Rect = tuple[int, int, int, int]  # closed (x0, y0, x1, y1), engine frame subtiles


class DeployRules(msgspec.Struct, frozen=True):
    """Placement rules the action mask and the engine MUST share.

    territory_model
        calibration.json arena.TERRITORY_MODEL, one of ``TERRITORY_MODELS``; anything
        else raises, so a registry change cannot be silently ignored by the mask.
    king_no_deploy_size / princess_no_deploy_size
        Full (width, height) in SUBTILES of each crown tower's NoDeploySize
        rectangle, from the card table's ``no_deploy_size_tiles`` (``card_table_path``; 2018
        buildings.csv NoDeploySizeW/H, read as tiles: 4/4 arena landmarks exact,
        ../RoyaleSim/tools/check_data.py). THE TROOP RULE: a troop may not be placed at a point
        inside the CLOSED rect, centred on the tower, of any ALIVE ENEMY crown
        tower. With every enemy tower up that is the whole enemy side; when one
        enemy princess falls, what opens on that side is the band between the far
        river bank and the enemy king rect: 8 half-rows (4 tiles).
        This mechanic replaced a rule both engines had invented: a fixed pocket of
        12 half-rows past the far bank on the fallen tower's side. That rule had no
        source and was 2 tiles deeper than the shipped rects allow. The shipped
        mechanic is used as it stands rather than the pocket re-tuned to match it.
    river_band_closed_to_troops
        True under "enemy_tower_no_deploy_rects": no troop on any half-row of the river
        band, even a dry bridge cell whose lane's princess has fallen. False under
        "..._open_bridge" (royalesim 0.1.21): the band has no rule of its own, the rects
        and the water decide, so a fallen lane's bridge takes a troop while a standing
        princess's rect, which reaches the far bank, still closes its own (the replays'
        bridge plays, and taps measured on client 16.402, 2026-10-07).
    building_territory
        placement.BUILDING_TERRITORY (``BUILDING_TERRITORY``): "own_half", a building on its
        own half only, even after a princess falls; or "enemy_tower_no_deploy_rects", its tap
        judged by the troop rule above with the river band closed, so a fallen princess's
        pocket takes a building (measured on client 16.635, royalesim 0.1.54).
    spell_as_deploy_no_deploy_cells
        placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS (``SPELL_AS_DEPLOY_NO_DEPLOY_CELLS``):
        "refuse", no card's tap may touch a NO_DEPLOY cell; or
        "client16635_can_place_on_buildings", a ROLLING card's tap skips that test (the
        Log, the Barbarian Barrel and the Royal Delivery onto their own king's block or the
        back-row strips), its territory and the water still judged (royalesim 0.1.55;
        0.1.72's default). ``RustEngine.rules()`` states the arm the engine plays on its
        card table, which from 0.1.72 is "refuse" on a table older than client 16.635's.
    tap_refusal
        placement.TAP_REFUSAL (``TAP_REFUSAL``): "touched_cells", a troop or building tap
        judged by every half-cell it touches and by its territory. The only arm implemented:
        the engine's "client16635_own_cell" is refused, as a ledger value and as an override.
    footprint_model
        calibration.json collision.BUILDING_FOOTPRINT_MODEL. Only
        "collision_radius_circle" is implemented; anything else raises so a
        calibration change cannot be silently ignored by the mask.
    """

    territory_model: str
    territory_status: str
    king_no_deploy_size: tuple[int, int]
    princess_no_deploy_size: tuple[int, int]
    footprint_model: str
    # What the engine does with a building tap whose POINT is legal but whose tile box
    # does not fit: "relocate_first_fitting_ring" moves it to the nearest place it
    # fits, so nothing on the board can make such a tap illegal, and "refuse" turns it
    # down. The mask asks this rather than assuming, because the two answers give a
    # building card different legal cells on the same board. Trailing and defaulted:
    # an engine that states nothing is the pre-relocation one.
    illegal_building_tap: str = "refuse"
    # Ticks from the start of a match during which the engine refuses EVERY deploy
    # (`match.DEPLOY_LOCKOUT_TICKS`, `DeployStatus.TOO_EARLY`). It is here because this
    # struct is the rules the mask and the engine must share, and a lockout the mask does
    # not know about is precisely a rule they do not share: the mask offers every card,
    # the engine refuses all of them, and a policy is penalised for obeying its own mask
    # on the opening steps of every battle.
    #
    # Trailing and defaulted to 0, which is BOTH "an engine that states nothing" and a
    # real arm -- calibration keeps 0 runnable as the behaviour this engine used to have,
    # so the value is read rather than assumed and 0 disables the rule honestly.
    deploy_lockout_ticks: int = 0
    # placement.TROOP_TOWER_TAPS: where a TROOP may be tapped around the crown towers
    # (``TROOP_TOWER_TAPS``). The mask reads it because the two arms give a troop card
    # different legal points on the same board: the half-open arm opens the own king
    # block's max edges and every tap whose tile overlaps an alive own crown tower, which
    # the engine then moves. Trailing and defaulted to the arm an engine without the key ran.
    troop_tower_taps: str = "closed_block"
    # spells.ILLEGAL_SPELL_TAP (``ILLEGAL_SPELL_TAP``): what the engine does with a spell
    # tapped outside its territory or, in troop territory, on water. Under the clamp it accepts
    # the tap at the column's first legal tile; the mask still refuses it, as for a troop.
    illegal_spell_tap: str = "refuse"
    # placement.ILLEGAL_TROOP_TAP (``ILLEGAL_TROOP_TAP``): what the engine does with a troop
    # tapped outside its territory. Under the moving arm it accepts the tap at the legal tile
    # centre nearest it; the mask still refuses it, deliberately (``mask_disagreements``).
    illegal_troop_tap: str = "refuse"
    # placement.ENEMY_BUILDING_TAPS (``ENEMY_BUILDING_TAPS``): whether a troop tap on an ENEMY
    # building's box is moved off it as off an own one ("ignored": refused OCCUPIED).
    enemy_building_taps: str = "ignored"
    # The rest of the core's relocation rule (state.rs resolve_point, relocates_taps), each
    # with the arm an engine without the key ran: placement.SNAP_EVEN_CORNER, TAP_SNAP,
    # TROOP_BUILDING_TAPS, SPELL_AS_DEPLOY_TAPS and LIVE_BOTTLE_TAPS (the tuples of that name).
    snap_even_corner: str = "placer_frame"
    tap_snap: str = "none"
    troop_building_taps: str = "not_relocated"
    spell_as_deploy_taps: str = "spell_point"
    live_bottle_taps: str = "not_blocked"
    # match.OVERTIME_TIEBREAK: under "client_hp_drain" no play is accepted once a level
    # overtime has run out, while the drain decides the match (``plays_stopped``). The mask
    # reads it because ``game_over`` comes later, at the drain's end, and a mask that waits
    # for it offers every play of the tiebreak while the engine refuses them all GAME_OVER.
    # Trailing and defaulted to "", the rule of an engine that states none: no freeze.
    overtime_tiebreak: str = ""
    # placement.BUILDING_TERRITORY (``BUILDING_TERRITORY``): where a building's tap may go.
    # Trailing and defaulted to "own_half", the rule of an engine without the key.
    building_territory: str = OWN_HALF_BUILDINGS
    # placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS (``SPELL_AS_DEPLOY_NO_DEPLOY_CELLS``): whether a
    # rolling spell's tap may touch a NO_DEPLOY cell. Trailing and defaulted to "refuse", the
    # rule of an engine without the key.
    spell_as_deploy_no_deploy_cells: str = NO_DEPLOY_REFUSED
    # placement.TAP_REFUSAL (``TAP_REFUSAL``): which troop and building taps are refused. Only
    # "touched_cells" is implemented. Trailing and defaulted to it, the rule of an engine
    # without the key.
    tap_refusal: str = TOUCHED_CELLS

    @classmethod
    def load(cls, calibration: Calibration, cards_path: Path | None = None) -> DeployRules:
        model = str(calibration.value("collision.BUILDING_FOOTPRINT_MODEL"))
        if model != "collision_radius_circle":
            raise NotImplementedError(
                f"BUILDING_FOOTPRINT_MODEL={model!r}: only collision_radius_circle is implemented"
            )
        territory = str(calibration.value("arena.TERRITORY_MODEL"))
        if territory not in TERRITORY_MODELS:
            raise NotImplementedError(
                f"TERRITORY_MODEL={territory!r}: only {TERRITORY_MODELS} is implemented"
            )
        try:
            illegal_tap = str(calibration.value("placement.ILLEGAL_TAP"))
        except KeyError:
            illegal_tap = "refuse"
        if illegal_tap not in ILLEGAL_BUILDING_TAP:
            raise NotImplementedError(
                f"ILLEGAL_TAP={illegal_tap!r}: only {sorted(ILLEGAL_BUILDING_TAP)} are implemented"
            )
        try:
            tower_taps = str(calibration.value("placement.TROOP_TOWER_TAPS"))
        except KeyError:
            tower_taps = "closed_block"
        if tower_taps not in TROOP_TOWER_TAPS:
            raise NotImplementedError(
                f"placement.TROOP_TOWER_TAPS={tower_taps!r}: only {list(TROOP_TOWER_TAPS)} are "
                "implemented in the action mask"
            )
        # THE REST OF THE RELOCATION RULE, read whatever the tower arm: the core judges the
        # body of a card placed as a troop where its tap RESOLVES whenever ANY relocation is on
        # (state.rs check_position, relocates_taps), the live bottle's included, and that is
        # where placement.TAP_SNAP snaps it. Each key is read with the arm an engine without
        # it ran, and an arm the mask does not implement is refused.
        def arm(key: str, arms: tuple[str, ...], old: str) -> str:
            try:
                value = str(calibration.value(f"placement.{key}"))
            except KeyError:
                return old
            if value not in arms:
                raise NotImplementedError(
                    f"placement.{key}={value!r}: the mask implements {list(arms)}"
                )
            return value

        snap = arm("SNAP_EVEN_CORNER", SNAP_EVEN_CORNER, "placer_frame")
        tap_snap = arm("TAP_SNAP", TAP_SNAP, "none")
        building_taps = arm("TROOP_BUILDING_TAPS", TROOP_BUILDING_TAPS, "not_relocated")
        spell_taps = arm("SPELL_AS_DEPLOY_TAPS", SPELL_AS_DEPLOY_TAPS, "spell_point")
        bottle_taps = arm("LIVE_BOTTLE_TAPS", LIVE_BOTTLE_TAPS, "not_blocked")
        troop_tap = arm("ILLEGAL_TROOP_TAP", ILLEGAL_TROOP_TAP, "refuse")
        enemy_buildings = arm("ENEMY_BUILDING_TAPS", ENEMY_BUILDING_TAPS, "ignored")
        building_territory = arm("BUILDING_TERRITORY", BUILDING_TERRITORY, OWN_HALF_BUILDINGS)
        spell_no_deploy = arm(
            "SPELL_AS_DEPLOY_NO_DEPLOY_CELLS", SPELL_AS_DEPLOY_NO_DEPLOY_CELLS, NO_DEPLOY_REFUSED
        )
        tap_refusal = arm("TAP_REFUSAL", TAP_REFUSAL, TOUCHED_CELLS)
        try:
            spell_tap = str(calibration.value("spells.ILLEGAL_SPELL_TAP"))
        except KeyError:
            spell_tap = "refuse"
        if spell_tap not in ILLEGAL_SPELL_TAP:
            raise NotImplementedError(
                f"spells.ILLEGAL_SPELL_TAP={spell_tap!r}: the mask implements "
                f"{list(ILLEGAL_SPELL_TAP)}"
            )
        try:
            tiebreak = str(calibration.value("match.OVERTIME_TIEBREAK"))
        except KeyError:
            tiebreak = ""
        try:
            lockout = int(calibration.value("match.DEPLOY_LOCKOUT_TICKS"))
        except KeyError:
            lockout = 0
        if lockout < 0:
            raise ValueError(f"DEPLOY_LOCKOUT_TICKS={lockout}: a lockout cannot be negative")
        subtile = calibration.int("representation.SUBTILE_PER_TILE")
        cards_file = cards_path or card_table_path(card_table_arm(calibration))
        sizes = load_tower_no_deploy_sizes(cards_file)

        def in_subtiles(name: str) -> tuple[int, int]:
            w, h = sizes[name]
            if (w * subtile) % 2 or (h * subtile) % 2:
                raise ValueError(f"{name} NoDeploySize half-extent is not an integer subtile")
            return w * subtile, h * subtile

        return cls(
            territory_model=territory,
            territory_status=(
                f"{calibration.status('arena.TERRITORY_MODEL')}: rects from cards.json "
                "no_deploy_size_tiles; "
                + (
                    "river band closed to troops is a guess"
                    if territory == CLOSED_RIVER_BAND
                    else "a fallen lane's bridge open to troops, as replays and taps on "
                    "client 16.402 show"
                )
            ),
            king_no_deploy_size=in_subtiles(KING_TOWER_NAME),
            princess_no_deploy_size=in_subtiles(PRINCESS_TOWER_NAME),
            footprint_model=model,
            illegal_building_tap=illegal_tap,
            deploy_lockout_ticks=lockout,
            troop_tower_taps=tower_taps,
            illegal_spell_tap=spell_tap,
            illegal_troop_tap=troop_tap,
            enemy_building_taps=enemy_buildings,
            snap_even_corner=snap,
            tap_snap=tap_snap,
            troop_building_taps=building_taps,
            spell_as_deploy_taps=spell_taps,
            live_bottle_taps=bottle_taps,
            overtime_tiebreak=tiebreak,
            building_territory=building_territory,
            spell_as_deploy_no_deploy_cells=spell_no_deploy,
            tap_refusal=tap_refusal,
        )

    @property
    def river_band_closed_to_troops(self) -> bool:
        """Whether no troop may stand on any half-row of the river band (the territory model
        before royalesim 0.1.21); under ``OPEN_BRIDGE`` the rects and the water decide."""
        return self.territory_model == CLOSED_RIVER_BAND

    @property
    def buildings_take_troop_rects(self) -> bool:
        """Whether a building's tap is judged by the alive enemy rects, the river band closed
        (placement.BUILDING_TERRITORY = enemy_tower_no_deploy_rects), not by the own half."""
        return self.building_territory == BUILDINGS_IN_TROOP_RECTS

    @property
    def rolling_skips_no_deploy(self) -> bool:
        """Whether a ROLLING card's tap skips the NO_DEPLOY test
        (placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS = client16635_can_place_on_buildings)."""
        return self.spell_as_deploy_no_deploy_cells == ROLLING_SKIPS_NO_DEPLOY

    def no_deploy_rect(self, slot: int, cx: int, cy: int) -> Rect:
        """The closed NoDeploySize rect of a crown tower in ``slot`` centred at (cx, cy)."""
        w, h = self.king_no_deploy_size if slot == TowerSlot.KING else self.princess_no_deploy_size
        return cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2

    def plays_stopped(self, state: BattleState) -> bool:
        """Whether the engine accepts no play now although the match is not over: a level
        overtime has run out under the client's drain tiebreak (state.rs ``tiebreak_frozen``,
        MockEngine ``_past_level_overtime``; measured on client 16.402, no play lands from
        t6000). The engine refuses every play and press then with GAME_OVER."""
        return (
            self.overtime_tiebreak == "client_hp_drain"
            and state.overtime
            and not state.game_over
            and state.tick >= state.regular_ticks + state.overtime_ticks
        )

    def tower_rects(self, arena: Arena, owner: int) -> list[Rect]:
        """[TowerSlot] -> the rect of ``owner``'s tower at its ARENA centre, alive or not."""
        rects = [self.no_deploy_rect(TowerSlot.KING, *arena.king_centers[owner])]
        for slot in (TowerSlot.LEFT, TowerSlot.RIGHT):
            rects.append(self.no_deploy_rect(slot, *arena.princess_centers[owner][slot - 1]))
        return rects


def rect_contains(r: Rect, x: int, y: int) -> bool:
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


# --------------------------------------------------------------------------
# MatchSetup spawn rule (every engine refuses the same specs, for the same reason)
# --------------------------------------------------------------------------


def touched_half_cells(arena: Arena, x: int, y: int) -> list[tuple[int, int]]:
    """(hx, hy) of every half-cell a point touches: closed cells, clamped to the grid.

    A point on a half-cell boundary touches both neighbours. This is the Rust
    engine's ``Arena::touching_bits`` (axis_span clamps to [0, n-1]), which is
    what makes a centre on the exact river bank line count as touching water.
    """
    h = arena.half_size

    def span(v: int, n: int) -> list[int]:
        i = v // h
        lo = i - 1 if v % h == 0 else i
        return list(range(max(lo, 0), min(i, n - 1) + 1))

    return [(hx, hy) for hy in span(y, arena.hy) for hx in span(x, arena.hx)]


def spawn_violation(arena: Arena, cards: Sequence[CardInfo], spec: SpawnSpec) -> str | None:
    """Why ``spec`` may not be placed at reset, or None. THE rule for every engine.

    ORDER AND MEANING (the Rust engine's ``scenario_spawn_now``, state.rs, is the
    authority; this states it so MockEngine and RustEngine refuse identically):
      1. team is BLUE or RED;
      2. card_id is in the catalogue, and is a TROOP or BUILDING card (spells and
         rolling spells are not units);
      3. out of arena: the centre outside the CLOSED arena rectangle
         [0, W] x [0, H] (Rust ``Arena::in_bounds``; deploys use the open interior,
         spawns the closed one -- the engine's choice, recorded not argued);
      4. on water: a non-flying unit (ground troop OR building) whose centre
         touches any WATER half-cell, closed cells (``touched_half_cells``). So
         the exact bank line y = 15 tiles is water off the bridges, and a bridge
         edge x = 2.5 tiles inside the river band is water;
      5. hp: -1 (full) or 1 <= hp <= the card's ``CardInfo.hitpoints`` (the per-unit
         max at the level the engine runs cards at). The Rust core itself accepts
         any hp >= 0; the adapter enforces this before the core sees it.
    Flying units may spawn over water.
    """
    if spec.team not in TEAMS:
        return f"bad spawn team {spec.team}"
    if not 0 <= spec.card_id < len(cards):
        return f"unknown card id {spec.card_id}"
    card = cards[spec.card_id]
    if card_is_spell(card):
        return f"spawns must be unit or building cards, {card.name} is not"
    if not (0 <= spec.x <= arena.width and 0 <= spec.y <= arena.height):
        return f"spawn {card.name} at ({spec.x}, {spec.y}): out of arena"
    if not card.flying and any(
        arena.grid[hy][hx] & BIT_WATER for hx, hy in touched_half_cells(arena, spec.x, spec.y)
    ):
        return f"spawn {card.name} at ({spec.x}, {spec.y}): on water"
    if spec.hp != -1 and not 1 <= spec.hp <= card.hitpoints:
        return f"spawn {card.name} hp {spec.hp} outside -1 or [1, {card.hitpoints}]"
    return None


def validate_spawns(arena: Arena, cards: Sequence[CardInfo], spawns: Sequence[SpawnSpec]) -> None:
    """Raise ValueError for the first spec ``spawn_violation`` refuses."""
    for sp in spawns:
        why = spawn_violation(arena, cards, sp)
        if why is not None:
            raise ValueError(why)


def spawn_order_key(
    arena: Arena, cards: Sequence[CardInfo], spec: SpawnSpec
) -> tuple[int, int, int, str, int]:
    """Canonical spawn order of a valid ``MatchSetup`` spec (see ``SpawnSpec``).

    ``(team, own-frame y, own-frame x, card NAME, resolved hp)`` -- exactly the Rust
    core's key (state.rs ``scenario_spawn_batch``: ``(team, to_frame y, to_frame x,
    name, hp)``). Team first, so the order -- and with it every uid and state_hash --
    is invariant under ANY permutation of the list, not only within a team.

    THE CARD IS COMPARED BY NAME, NOT BY CATALOGUE ID, and the two are not
    interchangeable. Any total order on cards keeps ONE engine list-order-free and
    seat-symmetric, but two engines with different orders give same-team specs on one
    own-frame point with different cards different ``team_seq``, and so different
    tie-breaks. The Rust core sorts by card NAME, so this does too, and the two agree
    exactly: Python ``str`` ordering (code points) equals Rust ``String`` ordering
    (UTF-8 bytes) for every string. tests/test_parity_hardening.py holds the engines
    together with a catalogue whose id order is the reverse of its name order.
    """
    ox, oy = to_own(arena, spec.team, spec.x, spec.y)
    card = cards[spec.card_id]
    hp = card.hitpoints if spec.hp == -1 else spec.hp
    return spec.team, oy, ox, card.name, hp


I32_RANGE = (-(2**31), 2**31 - 1)
I64_RANGE = (-(2**63), 2**63 - 1)
U32_MAX = 2**32 - 1


def setup_violation(arena: Arena, cards: Sequence[CardInfo], setup: MatchSetup) -> str | None:
    """Why ``setup`` may not start a battle, or None. See ``MatchSetup`` for the table.

    Reads nothing but its arguments, so an engine that calls it BEFORE touching its
    state cannot be left half-reset by a refusal. Messages for the core-owned rules
    are the Rust core's own (py.rs ``Battle.reset``, state.rs
    ``scenario_set_tower_hp``), so one reason reads the same from either engine.
    """
    if len(setup.decks) != 2 or any(len(d) != DECK_SIZE for d in setup.decks):
        return "setup.decks must be two lists of DECK_SIZE card ids"
    for d in setup.decks:
        for cid in d:
            if not 0 <= cid < len(cards):
                return f"unknown card id {cid}"
    if setup.shuffle not in tuple(ShuffleMode):
        return f"unknown shuffle mode {setup.shuffle}"
    if not 0 <= setup.start_tick <= U32_MAX:
        return f"start_tick {setup.start_tick} outside [0, {U32_MAX}]"
    if setup.elixir_milli is not None:
        if len(setup.elixir_milli) != 2:
            return "elixir_milli must have two entries"
        for e in setup.elixir_milli:
            if not I64_RANGE[0] <= e <= I64_RANGE[1]:
                return f"elixir_milli {e} does not fit i64"
    if setup.tower_hp is not None:
        if len(setup.tower_hp) != 2 or any(len(row) != len(TowerSlot) for row in setup.tower_hp):
            return "tower_hp must be [team][3]"
        for row in setup.tower_hp:
            for hp in row:
                if not I32_RANGE[0] <= hp <= I32_RANGE[1]:
                    return f"tower hp {hp} does not fit i32"
            if row[TowerSlot.KING] <= 0:
                return "a battle cannot start with a destroyed king tower"
    for sp in setup.spawns:
        why = spawn_violation(arena, cards, sp)
        if why is not None:
            return why
    if setup.levels is not None:
        if len(setup.levels) != 2:
            return "levels must be [blue, red]"
        for t, side in enumerate(setup.levels):
            if side and len(side) != len(setup.decks[t]):
                return (
                    f"levels[{t}] has {len(side)} entries for a deck of {len(setup.decks[t])}: "
                    "one level per deck card, or none"
                )
            for lv in side:
                if not I32_RANGE[0] <= lv <= I32_RANGE[1]:
                    return f"level {lv} does not fit i32"
    if setup.tower_levels is not None:
        if len(setup.tower_levels) != 2:
            return "tower_levels must be [blue, red]"
        for lv in setup.tower_levels:
            if not I32_RANGE[0] <= lv <= I32_RANGE[1]:
                return f"level {lv} does not fit i32"
    return None


def setup_asks_levels(setup: MatchSetup) -> bool:
    """Whether ``setup`` asks for any level other than the engine's own: an empty side and
    None both ask for nothing, so an engine without levels can still run them."""
    return bool(setup.tower_levels is not None or any(setup.levels or ()))


def validate_setup(arena: Arena, cards: Sequence[CardInfo], setup: MatchSetup) -> None:
    """Raise ValueError with ``setup_violation``'s reason. Call before any state changes."""
    why = setup_violation(arena, cards, setup)
    if why is not None:
        raise ValueError(why)


# --------------------------------------------------------------------------
# The protocol
# --------------------------------------------------------------------------


@runtime_checkable
class Engine(Protocol):
    """A deterministic two-player battle engine.

    Contract, method by method:

    cards()        Static card catalogue. ``cards()[i].card_id == i``. Never
                   changes after construction.
    arena()        Static arena geometry in integer subtiles.
    rules()        The placement rules shared with the action mask.
    reset(seed, setup)
                   Start a new battle. Same (seed, setup) must give a bit-identical
                   battle. The engine owns its RNG; there is no global randomness.
                   A setup ``setup_violation`` refuses (spawns included) raises
                   ValueError with that reason and leaves the previous battle
                   untouched -- validate everything, then mutate. Spawn list order
                   does not matter (``SpawnSpec``).
    check_deploy(command) -> int
                   PURE query: the DeployStatus ``step`` would give this command
                   if it were the only command this step. Must not mutate state.
    step(commands, ticks) -> list[DeployResult]
                   All commands are validated against the CURRENT state (the one
                   ``state()`` returns), so both teams' commands are simultaneous.
                   At most one command per team; a second gets DUPLICATE_TEAM
                   (decided in input order). Accepted commands are PAID at once --
                   elixir spent, hand cycled, even when ``ticks == 0`` -- in canonical
                   (team, hand slot) order, so the resulting state and state_hash do
                   not depend on the list order; their units/spells materialise in
                   the first tick, whose elixir regeneration lands on the reduced
                   bar (the Rust engine's order, py.rs apply_commands; unsourced for
                   the live game). Then the engine advances ``ticks`` ticks
                   (stopping early if the game ends). Returns one result per
                   command, in input order.
    state() -> BattleState
                   Snapshot of the current state. Must be a pure function of the
                   battle so far (no wall clock, no object identity). ``spells`` and
                   the entity status timers are what the engine models: an engine
                   whose spells resolve within a tick reports no spell objects, one
                   without status effects reports 0 timers (MockEngine, both).
    save_state() -> bytes / load_state(blob)
                   Exact round trip, including RNG state: load then step must equal
                   having never saved. Used for curriculum starts and search.
                   ``load_state`` raises ValueError, leaving the running battle
                   untouched, when a hand, the cycle queue, a pending deploy or a
                   non-tower board entity names a card this engine's catalogue does
                   not have. Cards are matched by NAME, so a snapshot loads into a
                   catalogue that is a permuted superset of the one it was saved
                   from and plays the same cards. (Rust ``catalogue_violation``.
                   Without the check, a snapshot read through another catalogue
                   plays a Knight as a Valkyrie.)
    state_hash() -> int
                   64-bit digest of the full internal state (RNG included), stable
                   across processes. Replays check it periodically.
    """

    def cards(self) -> Sequence[CardInfo]: ...

    def arena(self) -> Arena: ...

    def rules(self) -> DeployRules: ...

    def reset(self, seed: int, setup: MatchSetup) -> None: ...

    def check_deploy(self, command: DeployCommand) -> int: ...

    def step(self, commands: Sequence[DeployCommand], ticks: int) -> list[DeployResult]: ...

    def state(self) -> BattleState: ...

    def save_state(self) -> bytes: ...

    def load_state(self, blob: bytes) -> None: ...

    def state_hash(self) -> int: ...


# --------------------------------------------------------------------------
# Frame helpers shared by obs / action / reward so they cannot disagree
# --------------------------------------------------------------------------


def to_own(arena: Arena, team: int, x: int, y: int) -> tuple[int, int]:
    """Engine frame -> team's own frame (an involution)."""
    if team == BLUE:
        return x, y
    return arena.width - x, arena.height - y


def to_engine(arena: Arena, team: int, x_own: int, y_own: int) -> tuple[int, int]:
    return to_own(arena, team, x_own, y_own)


def mirror_state(arena: Arena, s: BattleState) -> BattleState:
    """The same battle with the teams' seats swapped.

    Positions rotate 180 degrees and team ids swap. Tower slots are already
    own-frame, so they are unchanged. Obs/mask for Red on the mirror must equal
    obs/mask for Blue on the original, bit for bit.

    EVERY ENGINE-FRAME VALUE TURNS: positions and footprints, a unit's ``facing`` (a
    direction, so it negates), a tunneller's landing point (``dest_x``/``dest_y``, unless
    -1, "none"), spells and projectiles with their aim points, and each waiting play's tap
    (``PlayerState.pending`` kind 0; a press has no tap). Before 2026-11-11 facing, dest,
    pending and projectiles were left in the original frame, and the seat-flip gate, fed
    MockEngine states that leave them at their defaults, could not see it.

    In a ``BattleExtraState`` (``RustEngine.set_state_extras``) the landing points (``land_x``,
    ``land_y``), each arrow of a volley and the ``areas`` turn too.
    """
    w, h = arena.width, arena.height

    def more(e: EntityState) -> dict[str, int]:
        if not isinstance(e, EntityExtraState):
            return {}
        return {
            k: size - v
            for k, v, size in (("land_x", e.land_x, w), ("land_y", e.land_y, h))
            if v is not None and v >= 0
        }

    def arrows(sp: SpellState) -> dict[str, Any]:
        if not isinstance(sp, SpellExtraState) or sp.arrows is None:
            return {}
        return {"arrows": tuple(_turned_points(a, w, h) for a in sp.arrows)}

    ents = [
        msgspec.structs.replace(
            e,
            team=1 - e.team,
            x=w - e.x,
            y=h - e.y,
            facing=(-e.facing[0], -e.facing[1]),
            dest_x=w - e.dest_x if e.dest_x >= 0 else e.dest_x,
            dest_y=h - e.dest_y if e.dest_y >= 0 else e.dest_y,
            # A closed box rotates corner to corner: the far corner becomes the near one.
            footprint=(
                None
                if e.footprint is None
                else (
                    w - e.footprint[2],
                    h - e.footprint[3],
                    w - e.footprint[0],
                    h - e.footprint[1],
                )
            ),
            **more(e),
        )
        for e in s.entities
    ]
    # Spell centres and aim points rotate like positions; delay, roll progress and
    # hit counts are frame-free.
    spells = [
        msgspec.structs.replace(
            sp,
            team=1 - sp.team,
            x=arena.width - sp.x,
            y=arena.height - sp.y,
            aim_x=arena.width - sp.aim_x,
            aim_y=arena.height - sp.aim_y,
            **arrows(sp),
        )
        for sp in s.spells
    ]
    projectiles = [
        msgspec.structs.replace(
            p, team=1 - p.team, x=w - p.x, y=h - p.y, aim_x=w - p.aim_x, aim_y=h - p.aim_y
        )
        for p in s.projectiles
    ]

    def turned(rows: list[list[int]]) -> list[list[int]]:
        return [[r[0], r[1], w - r[2], h - r[3], *r[4:]] if r[0] == 0 else list(r) for r in rows]

    players = [
        msgspec.structs.replace(s.players[RED], team=BLUE, pending=turned(s.players[RED].pending)),
        msgspec.structs.replace(s.players[BLUE], team=RED, pending=turned(s.players[BLUE].pending)),
    ]
    winner = s.winner
    if winner in (Winner.BLUE, Winner.RED):
        winner = 1 - winner
    frame: dict[str, Any] = {}
    if isinstance(s, BattleExtraState) and s.areas is not None:
        frame["areas"] = [
            msgspec.structs.replace(_turned_points(a, w, h), team=1 - a.team) for a in s.areas
        ]
    return msgspec.structs.replace(
        s, entities=ents, players=players, winner=winner, spells=spells, projectiles=projectiles,
        **frame,
    )


def _turned_points(row: Any, w: int, h: int) -> Any:
    """An ``ArrowRow`` or ``AreaRow`` with its place and its aim turned 180 degrees."""
    return msgspec.structs.replace(
        row, x=w - row.x, y=h - row.y, aim_x=w - row.aim_x, aim_y=h - row.aim_y
    )


@lru_cache(maxsize=1)
def default_calibration() -> Calibration:
    return Calibration.load()


def calibration_values(raw: dict[str, Any]) -> dict[str, Any]:
    """Every ``section.KEY -> value`` in a calibration document (prose excluded)."""
    out: dict[str, Any] = {}
    for section, entries in raw.items():
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            if isinstance(entry, dict) and "value" in entry:
                out[f"{section}.{key}"] = entry["value"]
    return out


def calibration_digest(calibration: Calibration | None = None) -> str:
    """A short hash of every calibration VALUE, for a checkpoint to pin.

    Values only, so reworded prose or a changed ``status`` does not invalidate a
    checkpoint while a changed constant does. ``rust_engine.build_digest`` is the
    same hash over the data the compiled engine was built with, so a checkpoint
    that carries both says whether the two agreed when it was written.
    """
    cal = calibration if calibration is not None else default_calibration()
    blob = json.dumps(calibration_values(cal.raw), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# The elixir bar's arithmetic, in one place
# --------------------------------------------------------------------------


class ElixirLaw(msgspec.Struct, frozen=True):
    """How an elixir bar fills, as integers, from calibration.json and globals.csv.

    WHY IT IS HERE AND NOT IN THE ENGINE
        ``obs.py`` counts the opponent's elixir the way a player does -- from the
        plays it sees and the regeneration rate everyone knows -- and the count is
        only worth having if it is EXACT against the bar the engine keeps. Two
        copies of the law would be two chances to drift, so this is the one copy;
        the engines derive their own from the same calibration keys and
        tests/test_env_obs.py holds this against a played-out MockEngine battle,
        tick by tick, including the seeding round trip.

    THE FINE UNIT
        Milli-elixir cannot carry the law: at TICK_MS 50 and MANA_REGEN_MS_1X
        28000 a tick is worth 17.857... milli, so a milli-space sum drifts within
        one match. One elixir is ``scale`` = lcm(regen 1x, regen 2x) fine units
        instead, which makes the per-tick gain an integer under both rates
        (checked at load). ``elixir_milli`` on the wire is ``fine * 1000 //
        scale``, a floor, so ``from_milli`` inverts it exactly only while
        ``scale`` is a multiple of 1000 (``seed_is_exact``).

    THE RATE
        1x below ``regular_ticks - speedup_ticks``, 2x from there on, where the
        threshold is globals.csv MANA_SPEED_UP_WHEN_REMAINING_SECONDS (not in
        calibration.json yet; MockEngine reads the same row). Overtime is always
        past the threshold under the shipped numbers, so the flag never decides
        the rate on its own; it is taken as 2x anyway rather than relying on that.

    TRIPLE ELIXIR. From ``match.MANA_TRIPLE_AFTER_OVERTIME_S`` into overtime the bar fills in
        ``match.MANA_REGEN_MS_OVERTIME`` (RoyaleSim 1e843ea: 60 s and 9300 ms; the tick that runs
        from 4800 is the first). That gain is TRUNCATED in the same unit, as the engine's is
        (``gain_3x``: 1505 a tick where the exact rate is 1505.4), so it is the engine's bar
        that is modelled and not the game's. ``rate_at`` says 3 there, as the engine's
        ``elixir_rate`` does from RoyaleSim df69520 (1e843ea's said 2, a defect of its report,
        not of its bar). A calibration without the keys has no third rate; one whose
        overtime regen is the 2x one (every table before 1e843ea) has a third rate equal to it.
        ``seed_fine``'s lattice is the 1x and 2x gains', so a bar seeded past the switch can
        be off by less than one milli-elixir's worth, and ``MatchMemory.exact`` says so.
    """

    scale: int  # fine units per elixir
    gain_1x: int  # fine units gained per tick at 1x
    gain_2x: int
    cap_fine: int  # MAX_MANA in fine units
    tick_ms: int
    speedup_ticks: int  # ticks before the end of regulation at which 2x starts
    gain_3x: int = 0  # fine units per tick at the overtime rate, truncated; 0: no third rate
    triple_ticks: int = 0  # ticks into overtime at which it starts

    @classmethod
    def load(cls, calibration: Calibration | None = None) -> ElixirLaw:
        cal = calibration if calibration is not None else default_calibration()
        r1 = cal.int("match.MANA_REGEN_MS_1X")
        r2 = cal.int("match.MANA_REGEN_MS_2X")
        tick_ms = cal.int("time.TICK_MS")
        max_mana = cal.int("match.MAX_MANA")
        scale = r1 * r2 // gcd(r1, r2)
        gains = {}
        for rate, regen in ((1, r1), (2, r2)):
            per_tick = tick_ms * max_mana * scale // regen
            if per_tick * regen != tick_ms * max_mana * scale:
                raise ValueError(f"elixir gain per tick at {rate}x is not exact")
            gains[rate] = per_tick
        speedup_s = load_globals_csv().get("MANA_SPEED_UP_WHEN_REMAINING_SECONDS", (None, None))[0]
        if speedup_s is None:
            raise KeyError("globals.csv lacks MANA_SPEED_UP_WHEN_REMAINING_SECONDS")
        try:
            r3 = cal.int("match.MANA_REGEN_MS_OVERTIME")
            after_s = cal.int("match.MANA_TRIPLE_AFTER_OVERTIME_S")
        except KeyError:
            r3, after_s = 0, 0
        return cls(
            scale=scale,
            gain_1x=gains[1],
            gain_2x=gains[2],
            cap_fine=max_mana * scale,
            tick_ms=tick_ms,
            speedup_ticks=-(-speedup_s * 1000 // tick_ms),
            gain_3x=tick_ms * max_mana * scale // r3 if r3 > 0 else 0,
            triple_ticks=-(-after_s * 1000 // tick_ms),
        )

    @property
    def seed_is_exact(self) -> bool:
        """Whether ``to_milli(from_milli(m)) == m`` for every reachable m."""
        return self.scale % 1000 == 0

    def to_milli(self, fine: int) -> int:
        return fine * 1000 // self.scale

    def from_milli(self, milli: int) -> int:
        """The engine's own seeding: ``elixir_milli`` back into fine units."""
        return milli * self.scale // 1000

    def seed_fine(self, milli: int) -> int:
        """A reported bar back into fine units, snapped onto the reachable lattice.

        ``from_milli`` is a floor, and the floor is only exact for a bar the engine
        seeded from that same milli value. A bar that has been RUNNING is a start
        plus gains minus spends, and every one of those is a multiple of
        ``gcd(gain_1x, gain_2x)``, so it sits on a lattice with that spacing. The
        milli window for one reported value is ``scale / 1000`` fine units wide --
        28 at the shipped numbers, against a spacing of 500 -- so the window holds
        AT MOST ONE lattice point, and the snap is unambiguous.

        Both cases are therefore exact: a running bar snaps back to itself, and a
        bar seeded off the lattice by a MatchSetup (an odd ``elixir_milli``) has no
        lattice point in its window and keeps the floor, which is what the engine
        used. Without this, resuming from a Snapshot mid-battle starts the count up
        to ``scale / 1000 - 1`` fine units low and it never recovers.
        """
        lo = self.from_milli(milli)
        hi = lo + self.scale // 1000 - 1
        spacing = gcd(self.gain_1x, self.gain_2x)
        snapped = -(-lo // spacing) * spacing
        return snapped if snapped <= hi else lo

    def rate_at(self, tick: int, regular_ticks: int, overtime: bool = False) -> int:
        """The multiplier in force during the tick that runs FROM ``tick``."""
        if overtime and self.gain_3x and tick >= regular_ticks + self.triple_ticks:
            return 3
        if overtime or tick >= regular_ticks - self.speedup_ticks:
            return 2
        return 1

    def gain(self, rate: int) -> int:
        if rate == 1:
            return self.gain_1x
        if rate == 2:
            return self.gain_2x
        if rate == 3 and self.gain_3x:
            return self.gain_3x
        raise ValueError(f"unknown elixir rate {rate}")

    def regen(self, tick_from: int, tick_to: int, regular_ticks: int, overtime: bool) -> int:
        """Fine units a bar gains over ticks [tick_from, tick_to), ignoring the cap.

        The rate is a step function of the tick, so the interval splits in two at
        the speed-up threshold instead of being walked tick by tick.
        """
        if tick_to <= tick_from:
            return 0
        if overtime:
            if not self.gain_3x:
                return (tick_to - tick_from) * self.gain_2x
            triple_from = regular_ticks + self.triple_ticks
            fast = max(0, min(tick_to, triple_from) - tick_from)
            return fast * self.gain_2x + ((tick_to - tick_from) - fast) * self.gain_3x
        threshold = regular_ticks - self.speedup_ticks
        slow = max(0, min(tick_to, threshold) - tick_from)
        fast = (tick_to - tick_from) - slow
        return slow * self.gain_1x + fast * self.gain_2x

    def advance(
        self,
        fine: int,
        spent_elixir: int,
        tick_from: int,
        tick_to: int,
        regular_ticks: int,
        overtime: bool,
    ) -> tuple[int, int]:
        """One decision step of a bar: (new fine value, fine units lost to the cap).

        The engine pays accepted commands BEFORE the first tick (``Engine.step``),
        and regeneration is positive, so clamping once at the end is the same bar
        as clamping every tick.
        """
        raw = fine - spent_elixir * self.scale
        raw = max(0, raw) + self.regen(tick_from, tick_to, regular_ticks, overtime)
        return min(self.cap_fine, raw), max(0, raw - self.cap_fine)


@lru_cache(maxsize=1)
def default_elixir_law() -> ElixirLaw:
    return ElixirLaw.load()
