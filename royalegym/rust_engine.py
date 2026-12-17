"""RustEngine: ``protocol.Engine`` over the compiled Rust core (../RoyaleSim/crates/royalesim).

WHAT IT IS
    The adapter that lets ``ClashParallelEnv`` and everything else in royalegym run
    on the real engine with no change to the RL layer. The Rust side is
    ``royalesim.Battle`` (../RoyaleSim/crates/royalesim/src/py.rs). A step is one
    Rust call (validate, apply, tick N times with the GIL released); the state
    snapshot is one JSON byte string decoded straight into protocol structs.

CONVENTIONS, AND HOW EACH IS KNOWN RATHER THAN BELIEVED
    * Positions: protocol.py's engine frame IS the Rust frame (Blue defends low
      y, origin at Blue's back-left corner, integer subtiles). They pass through
      ``_engine_xy`` unchanged. tests/test_rust_engine.py cross-checks tower
      centres, passability of every half-cell and deploy legality over a grid
      against MockEngine, which reads the same arena.json independently.
    * Tower slots: protocol ``TowerSlot`` is named in the OWNER's frame under a
      180-degree seat rotation, so Red's own-LEFT princess is the engine's
      right-lane tower. The table is not typed in: ``_derive_slot_of_k`` matches
      the Rust tower centres to ``Arena.princess_centers`` / ``king_centers``
      (protocol's naming) and refuses to start if they are not a bijection.
    * Card ids: position in the catalogue (Supercell internal names from the card
      table the battle runs, e.g. "Archer" not "Archers").
    * Deploy reasons: Rust returns indices into ``DEPLOY_REASONS``, a list of
      ``DeployStatus`` NAMES, so no protocol number is copied into Rust.
    * Troop territory: the engine and the mask run the same shipped mechanic, the
      closed NoDeploySize rect of every alive enemy crown tower. The engine reads
      its sizes from the card table it runs, the mask from the ledger's table under
      ``data_dir()`` (``protocol.card_table_path``); construction compares
      ``Battle.tower_no_deploy_rects()`` and ``TERRITORY_MODEL`` with ``DeployRules``
      and refuses on any difference (``territory_differences``).
    * MatchSetup: ``protocol.validate_setup`` runs FIRST in ``reset``, before the
      core or this adapter touches anything, so a refused setup raises the
      Protocol's ValueError (same text as MockEngine) and the running battle is
      untouched. Checking only ``spawn_violation`` and the deck ids here would let
      start_tick -1 or 2**32, shuffle -1 and tower hp 2**31 reach PyO3 as an
      OverflowError, and a malformed tower_hp as an IndexError in the slot mapping --
      neither of which MockEngine raises. The core's
      own checks (py.rs ``Battle.reset``, state.rs ``scenario_spawn_now``) are the
      authority the protocol rules were written from; tests/test_rust_engine.py and
      tests/test_parity_hardening.py hold the two together by bypassing this check.
    * Spells: the catalogue kind code IS the deploy rule, mapped to
      ``Placement`` by ``_PLACEMENT_OF_KIND`` (0 TROOP, 1 BUILDING, 2 SPELL, 3
      ROLLING, 4 SPELL_NOT_ON_WATER, 5 TUNNEL, 6 MIRROR). A unit a spell releases
      (the Goblin Barrel's Goblins) is not a card; the core reports it under the releasing spell's
      catalogue id. ``state()`` decodes the core's live spell objects into
      ``BattleState.spells`` and the stun / knockback timers into ``EntityState``.

STALE BUILDS ARE REFUSED
    The Rust crate compiles calibration.json and arena.json in (``include_str!``).
    A calibration edited after the last ``maturin develop`` would silently run the
    old constants, so construction compares every calibration ``value`` and the
    arena with the files on disk and raises on any difference. The same check
    refuses a ``Calibration.with_override`` the compiled engine cannot honour.

THE CARD TABLE IS READ WHEN A BATTLE IS BUILT
    A ``royalesim.Battle`` runs the card table its calibration's ``cards.CARD_TABLE``
    names (the 16.635 table by default since royalesim 0.1.65; ``protocol.CARD_TABLES``).
    An engine built in a RoyaleSim checkout reads that table's file under the checkout's
    data/derived/ when it is constructed (card.rs ``CardDb::table_text``), so re-running
    ``tools/extract_cards.py`` there changes the next RustEngine's table at once: no
    rebuild, and no stale-build refusal. A wheel built elsewhere reads the copy compiled
    into it. ``ROYALESIM_DATA_DIR`` moves neither; it moves only what this package reads.
    So build in the checkout whose data you want.
    Which table an engine got is in its ``config()``: ``cards_json_fnv1a64`` (the hash
    RoyaleSim's replay fixtures record), ``cards_vintage`` and
    ``cards_json_hash_source`` (see ``RustEngine.card_table_stamp``).

WHAT DIFFERS FROM MockEngine ON PURPOSE (engine mechanics, not adapter choices)
    Cards and towers run at the engine's unified level (``card_level``, 9 on the
    2018 rarity table) where the mock uses CSV level 1; spells travel, roll, stun and
    knock back here and resolve instantly there; ``crowns_from_destroyed_towers=False``
    is refused.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import json
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import msgspec

from .mock_engine import RAW_CARD_PACK, RAW_CARD_PACK_TABLE_VINTAGE
from .protocol import (
    ABILITY_BUTTONS,
    BLUE,
    CARD_KINDS,
    CARD_TABLES,
    DEFAULT_DATA_DIR,
    ENTITY_EXTRA_FIELDS,
    HAND_SIZE,
    INSTALL_PAGE,
    NO_DEPLOY_REFUSED,
    RED,
    TEAMS,
    AreaRow,
    Arena,
    ArrowRow,
    BattleExtraState,
    BattleState,
    BuffRow,
    ButtonWindow,
    Calibration,
    CardInfo,
    DeployCommand,
    DeployResult,
    DeployRules,
    DeployStatus,
    EntityExtraState,
    EntityState,
    MatchSetup,
    Placement,
    ProjectileExtraState,
    ProjectileState,
    SpellExtraState,
    SpellState,
    TowerSlot,
    calibration_digest,
    calibration_values,
    card_is_spell,
    card_table_arm,
    card_table_path,
    data_dir,
    default_calibration,
    derived_cards_vintage,
    fnv1a64,
    mirror_state,
    setup_asks_levels,
    to_engine,
    validate_setup,
)

# The section of THIS repo's README that walks the install end to end. Spelled once,
# so the message below and the test that checks the heading is really there cannot
# drift apart. It was "Setup" until 2026-09-22 and no README here ever had that
# heading -- a dead pointer in the one message a reader reads when nothing works.
INSTALL_SECTION = "Install"
INSTALL_POINTER = f'the "{INSTALL_SECTION}" section of the RoyaleGym README.md'
#: The page for building the engine from a RoyaleSim checkout instead of installing it.
BUILD_PAGE = "docs/site/pages/build-from-source.md"


def core_import_message(error: object) -> str:
    """What a reader is told when the engine is not installed: the install page, whose line
    works before PyPI too, then the page for a source build."""
    return (
        f"The battle engine (royalesim) is not installed ({error}). Install it with the "
        f"install line on {INSTALL_PAGE}. To build it from a RoyaleSim checkout instead, "
        f"follow {BUILD_PAGE}: the data is extracted first, then `maturin develop --release`."
    )


try:  # the extension is optional: the package must import without it
    import royalesim as _core  # type: ignore[import-not-found]  # compiled, no stubs
except ImportError as _exc:  # pragma: no cover - exercised only on unbuilt trees
    _core = None
    # The one pointer a reader gets at the moment the engine has not built, which is
    # the moment they most need it to land somewhere. It names THIS repo's README and
    # the heading it really has; tests/test_install_pointers.py checks that the heading exists,
    # because a pointer nothing reads is a pointer that rots quietly.
    CORE_IMPORT_ERROR: str | None = core_import_message(_exc)
else:
    CORE_IMPORT_ERROR = None

# Rust kind codes in Battle.catalogue_json -> protocol Placement. The codes are the
# core's (py.rs ``kind_code``) and were numbered to equal Placement; the table is
# still spelled out so a new code raises at construction instead of mapping by accident.
_PLACEMENT_OF_KIND = {
    0: Placement.TROOP,
    1: Placement.BUILDING,
    2: Placement.SPELL,
    3: Placement.ROLLING,
    4: Placement.SPELL_NOT_ON_WATER,
    5: Placement.TUNNEL,
    6: Placement.MIRROR,
}
#: The catalogue columns this adapter reads BY POSITION, which must be the engine's first
#: ``CATALOGUE_FIELDS``. Later columns are found by name (``card_kind``).
CATALOGUE_PREFIX = (
    "name", "placement", "elixir", "count", "radius", "flying", "hitpoints", "footprint_tiles",
)
#: The champions of an engine whose catalogue has no ``champion`` column (RoyaleSim 0.1.3 and
#: before; checked card by card on 0.1.3 by which cards get an ability button with no form).
#: An engine that states the column is read from it instead, so a later champion is not missed.
CHAMPIONS_BEFORE_THE_COLUMN = frozenset({
    "MightyMiner", "SkeletonKing", "ArcherQueen", "GoldenKnight", "Monk", "LittlePrince",
    "Goblinstein", "BossBandit",
})
#: Ledger sections this package reads from the ledger OUTSIDE the engine (ElixirLaw, the
#: clock), so a ``calibration_overrides`` key in one of them would split the observation
#: from the engine: refused.
OVERRIDE_READ_HERE = frozenset({"match", "time"})
#: Keys of an ``OVERRIDE_READ_HERE`` section that this package does NOT read, so an override of
#: one goes to the core alone: the order of a tick's phases, which nothing here reads, and
#: when a delayed play's card leaves the hand (royalesim 0.1.60),
#: which the memories do not read: under a delay they take each play from the engine's report of
#: its run (``MatchMemory.observe``). Every other key of those sections stays refused.
OVERRIDE_CORE_ONLY = frozenset({"match.TICK_ORDER", "match.DELAYED_PLAY_HAND"})
#: Keys the action mask FOLLOWS: an override of one is applied to the engine's own
#: calibration too, so ``rules()`` state the arm the core runs, and the mask implements
#: every arm ``DeployRules`` accepts for it (tests/test_troop_tower_taps.py). Any OTHER key
#: the mask's rules read (recorded as ``Arena`` and ``DeployRules`` load) is refused as an
#: override: its arms are implemented for MockEngine's model or not at all, so the mask
#: would judge one rule and the core run another (placement.ILLEGAL_TAP = refuse is a box
#: fit in the core and a collision-circle test in the mask). Keys the mask never reads go
#: to the core alone. placement.ILLEGAL_TROOP_TAP and spells.ILLEGAL_SPELL_TAP are followed
#: although the mask refuses the taps their clamps move under both arms: ``mask_disagreements``
#: reads the arm to tell the clamp's acceptances (intended) from the engine's
#: (tests/test_clamped_taps.py).
OVERRIDE_FOLLOWED = frozenset(
    {
        "placement.TROOP_TOWER_TAPS",
        "placement.SNAP_EVEN_CORNER",
        "placement.TAP_SNAP",
        "placement.TROOP_BUILDING_TAPS",
        "placement.SPELL_AS_DEPLOY_TAPS",
        "placement.LIVE_BOTTLE_TAPS",
        "placement.ILLEGAL_TROOP_TAP",
        "spells.ILLEGAL_SPELL_TAP",
        "placement.ENEMY_BUILDING_TAPS",
        # Both arms: the tap's rule in the mask, the box the engine's
        # (tests/test_building_territory.py).
        "placement.BUILDING_TERRITORY",
        # Both arms: the cell rule and the spell clamp's zone verdict for a ROLLING card
        # (tests/test_spell_no_deploy_cells.py), on the card tables the core plays it on
        # (``rolling_spells_refused_no_deploy``).
        "placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS",
        # placement.TAP_REFUSAL is read and NOT followed: the mask implements touched_cells only,
        # so an override to another arm is refused (tests/test_tap_refusal_guard.py).
    }
)


#: RoyaleGym's OWN ARMS: the arm it runs of each key, where the compiled ledger lists that arm and
#: ships another. Both clamps (owner, 2026-10-10): RoyaleSim ships them at "refuse" for good, an
#: API choice (a direct engine user's out-of-territory tap is refused, not quietly moved), and
#: RoyaleGym turns them on, as the game moves such a tap, so an older RoyaleGym never meets a
#: changed default. The mask refuses the taps they move under either arm (``mask_disagreements``
#: tells their acceptances from the engine's), so a masked policy plays exactly as before.
#:
#: An explicit ``calibration_overrides`` entry for the key wins: "refuse" opts out. They are
#: recorded in ``config()`` as ``gym_arms`` and NEVER become a constructor parameter, nor may the
#: constructor take ``**kwargs``: RoyaleLearn's ``load_env`` refuses a record whose constructor
#: parameters differ from the engine's, so a parameter would strand every run and bot saved
#: before them (RoyaleLearn, measured 2026-10-10). Trace headers carry them with the overrides.
GYM_ARMS: dict[str, str] = {
    # Client 16.635's troop move since RoyaleGym 0.1.32 (0.1.23 to 0.1.31 passed client 15.535.29's
    # column clamp). A ledger that does not list it as a candidate gets none, and runs refuse.
    "placement.ILLEGAL_TROOP_TAP": "client16635_nearest_legal_tile",
    "spells.ILLEGAL_SPELL_TAP": "client16402_clamp_to_legal_edge",
}


def client_overrides(client: str) -> dict[str, Any]:
    """The ``calibration_overrides`` that run one game client's measured setup: royalesim's
    ``client_arms(client)``, decoded (it gives JSON text per key). Which clients there are is
    royalesim's: the current client's setup is the ledger itself, so its arms are {}, and a
    client it does not run is refused with a ValueError naming the ones it does.
    ``make_env(client=...)`` builds its engine with them."""
    if _core is None:
        raise ImportError(CORE_IMPORT_ERROR)
    return {key: json.loads(value) for key, value in _core.client_arms(client).items()}


def gym_arms(ledger: Mapping[str, Any], given: Mapping[str, Any]) -> dict[str, str]:
    """The ``GYM_ARMS`` this ledger lists (as a candidate or its value) and ships another arm of,
    less the keys ``given`` (the caller's ``calibration_overrides``) names."""
    out = {}
    for key, arm in GYM_ARMS.items():
        if key in given:
            continue
        section, _, name = key.partition(".")
        entry = ledger.get(section, {}).get(name)
        if not isinstance(entry, Mapping) or entry.get("value") == arm:
            continue
        listed = entry.get("candidates")
        if isinstance(listed, list) and arm in listed:
            out[key] = arm
    return out


class _ReadRecorder(Calibration):
    """A calibration that records every key read from it."""

    def __init__(self, raw: dict[str, Any]) -> None:
        super().__init__(raw)
        self.read: set[str] = set()

    def entry(self, key: str) -> dict[str, Any]:
        self.read.add(key)
        return super().entry(key)

# Deploy reason names the engine exports that are NOT a DeployStatus, on purpose.
# ENGINE_ERROR marks a failure a slot command cannot produce (py.rs DEPLOY_REASONS), and
# ``_status`` raises if it ever arrives. Every other exported name must be a DeployStatus
# member: construction refuses one that is not.
_UNMAPPED_REASONS = frozenset({"ENGINE_ERROR"})
_I32_MAX = 2**31 - 1


def core_available() -> bool:
    """Whether the battle engine (``royalesim``) is installed; ``CORE_IMPORT_ERROR`` says
    why not when it is not."""
    return _core is not None


@functools.lru_cache(maxsize=1)
def engine_binary_digest() -> str:
    """A short hash of the compiled extension FILE that is loaded, or "unknown".

    ``build_digest`` identifies the DATA an engine was built with. Nothing identified
    the CODE: the extension exposes no version, and its distribution version is a
    constant, so an engine rebuilt from a modified or uncommitted Rust tree was
    indistinguishable from the one before it. Every guard here, and the ones in the
    sibling repos, compared data and would have passed.

    This does not say which commit built it, which is the engine's to publish. It says
    whether the binary is the same binary, which is the part that was invisible: two
    builds from different sources do not produce the same file. Read it beside
    ``build_digest`` -- one moving without the other is the interesting case, and a
    result recorded against a binary nobody can identify is worth less than one that
    names it.

    Cached: about 4 ms over 2.3 MB, paid once per process. "unknown" rather than raising
    when the module is not a file on disk, because a missing provenance stamp should not
    stop a battle.

    TAKE IT IN THE PROCESS THAT PRODUCED THE RESULT. This describes the binary THIS
    process loaded. Fetched later from a second process it describes whatever is on disk
    by then, which is not the same claim and is the easier one to make by accident: a
    recording, a picture or a metrics row stamped after the fact says which engine exists
    now, not which engine made it. Record it beside the result, not beside the report.
    """
    if _core is None:
        raise ImportError(CORE_IMPORT_ERROR)
    # The COMPILED submodule, not the package. ``royalesim.__file__`` is a 119-byte
    # __init__.py that re-exports it, and hashing that would give a stamp identical
    # across every rebuild: a provenance check that can never notice anything, which is
    # worse than none because it reads as evidence. Tested for, below.
    native = getattr(_core, "royalesim", _core)
    path = getattr(native, "__file__", None)
    if not path or Path(path).suffix.lower() in {".py", ".pyc"}:
        return "unknown"
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


def build_digest() -> str:
    """A short hash of the data the loaded extension was COMPILED with.

    The same hash ``protocol.calibration_digest`` takes of calibration.json on
    disk, over the copy compiled into the extension, plus the arena it was built
    with. A checkpoint pins this next to the on-disk digest: equal means the
    policy was trained on an engine built from the data that is there now, and
    unequal says which way to look without needing the two files side by side.
    Module-level and also reachable as ``RustEngine.build_digest`` so it can be
    read without constructing an engine -- construction is exactly what refuses
    on a stale build. The card table is not in it, because it is not compiled in:
    ``RustEngine.card_table_stamp`` says which one an engine read.
    """
    if _core is None:
        raise ImportError(CORE_IMPORT_ERROR)
    values = calibration_values(json.loads(_core.EMBEDDED_CALIBRATION_JSON))
    arena = json.loads(_core.EMBEDDED_ARENA_JSON)
    arena.pop("provenance", None)
    blob = json.dumps(
        {"calibration": values, "arena": arena}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def stale_build_differences(calibration: Calibration, arena_path: Path | None = None) -> list[str]:
    """What differs between the compiled-in data and ``calibration`` / arena.json."""
    if _core is None:
        raise ImportError(CORE_IMPORT_ERROR)
    diffs = []
    built = calibration_values(json.loads(_core.EMBEDDED_CALIBRATION_JSON))
    now = calibration_values(calibration.raw)
    for key in sorted(set(built) | set(now)):
        if built.get(key, "<absent>") != now.get(key, "<absent>"):
            diffs.append(
                f"calibration {key}: built {built.get(key, '<absent>')!r}, "
                f"now {now.get(key, '<absent>')!r}"
            )
    p = arena_path or data_dir() / "derived" / "arena.json"
    built_arena = json.loads(_core.EMBEDDED_ARENA_JSON)
    now_arena = json.loads(p.read_text(encoding="utf-8"))
    built_arena.pop("provenance", None)
    now_arena.pop("provenance", None)
    if built_arena != now_arena:
        diffs.append(f"arena.json differs from the one compiled in ({p})")
    return diffs


# ---------------------------------------------------------------- the card table

#: What the compiled engine may call the FNV-1a 64 of the card table a Battle loaded,
#: looked up on the Battle in this order: a method or an attribute, giving 16 hex
#: digits or the integer. With none of them, the stamp is the file's, hashed from disk
#: at construction (``RustEngine.card_table_stamp``).
ENGINE_CARD_HASH_NAMES = ("cards_json_fnv1a64", "card_table_fnv1a64")
#: What the compiled engine may call the path of the cards.json it reads: a module
#: constant, or a static method or attribute of ``Battle``.
ENGINE_CARD_PATH_NAMES = ("CARDS_JSON_PATH", "cards_json_path")

# The core builds the path it reads a card table from as the crate's build directory
# followed by this (card.rs ``load_repo_file``). Both pieces are in the compiled
# extension as text, the directory right before the tail.
_CARD_PATH_TAIL = b"/../../data/derived/"
# Where an absolute path can start: a drive, a UNC share, or a POSIX root.
_PATH_ROOT = re.compile(rb"[A-Za-z]:[\\/]|\\\\|/")


def _extension_file() -> Path | None:
    """The compiled extension module file (``.pyd`` / ``.so``) behind ``royalesim``."""
    for module in (getattr(_core, "royalesim", None), _core):
        name = getattr(module, "__file__", None)
        if name and name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
            return Path(name)
    return None


@functools.cache
def _cards_json_in_build_checkout() -> Path | None:
    """data/derived/cards.json of the checkout the loaded extension was built in, or None.

    Read out of the extension itself, because nothing else knows: a wheel installed
    into a venv keeps no pointer back to the tree it was built from. The bytes before
    the build directory belong to whatever the linker put there, so each place an
    absolute path could start is tried, earliest first, and the first that names an
    existing file wins.
    """
    ext = _extension_file()
    if ext is None:
        return None
    blob = ext.read_bytes()
    at = blob.find(_CARD_PATH_TAIL)
    while at != -1:
        start = at
        # Back over text (printable ASCII or UTF-8), at most one long path's worth.
        while start > 0 and at - start < 4096 and 0x20 <= blob[start - 1] != 0x7F:
            start -= 1
        run = blob[start:at]
        for m in _PATH_ROOT.finditer(run):
            try:
                build_dir = run[m.start() :].decode("utf-8")
            except UnicodeDecodeError:
                continue
            # THE BUILD DIRECTORY MUST EXIST BEFORE ITS cards.json IS BELIEVED, and that
            # is a portability fix rather than a tightening. `Path(x, "..", ..).is_file()`
            # asks a DIFFERENT QUESTION on the two platforms: Windows normalises ".."
            # lexically and answers without the intermediate existing, while POSIX walks
            # each component and ENOENTs. Since this loop takes the FIRST candidate that is
            # a file, earliest first, the two platforms could pick DIFFERENT checkouts from
            # the same extension -- Windows accepting a short garbage candidate such as
            # "/crates/royalesim/../../data/derived/cards.json" that POSIX rejects. The
            # consequence is silent: `engine_cards_json_path` would label a card table with
            # a provenance that is confidently wrong. Requiring the directory to exist makes
            # both platforms strict and makes them agree. Found by a clean ubuntu CI runner
            # on 2026-09-23; it cannot be reproduced on Windows, which is the point.
            if not Path(build_dir).is_dir():
                continue
            candidate = Path(build_dir, "..", "..", "data", "derived", "cards.json")
            if candidate.is_file():
                return candidate.resolve()
        at = blob.find(_CARD_PATH_TAIL, at + 1)
    return None


def engine_cards_json_path() -> tuple[Path, str]:
    """(path, how it was found) of the cards.json the compiled engine reads.

    Not ``data_dir()``: ``ROYALESIM_DATA_DIR`` moves what this package reads and never
    what the engine reads. In order: the path the engine states, if it states one
    (``ENGINE_CARD_PATH_NAMES``), found by "engine"; the build directory compiled into
    the extension, "build checkout"; the sibling checkout of the documented layout,
    "sibling checkout", a fallback that is right only when the engine was built there.
    """
    if _core is None:
        raise ImportError(CORE_IMPORT_ERROR)
    for name in ENGINE_CARD_PATH_NAMES:
        for owner in (_core, _core.Battle):
            value = getattr(owner, name, None)
            if value is not None:
                return Path(value() if callable(value) else value), "engine"
    built = _cards_json_in_build_checkout()
    if built is not None:
        return built, "build checkout"
    return DEFAULT_DATA_DIR / "derived" / "cards.json", "sibling checkout"


def _checkout_derived_dir() -> Path | None:
    """data/derived/ of the checkout an engine built from a checkout reads its card tables
    from, or None for a wheel built elsewhere, which reads the copies compiled into it."""
    if _core is None:
        return None
    source = getattr(_core, "card_table_source", None)
    told = source() if callable(source) else ""
    if told.startswith("file:"):
        return Path(told[len("file:") :]).parent
    built = getattr(_core, "BUILD_DATA_DIR", None)  # exported by a build from a checkout only
    return Path(built, "derived") if isinstance(built, str) and built else None


def engine_card_table(arm: str | None = None) -> tuple[Path | None, str | None]:
    """(file, compiled text) of the card table ``arm`` that the compiled engine reads, the
    ledger's ``cards.CARD_TABLE`` when None: exactly one is set, or neither when the engine
    has no copy (it then refuses the arm). As card.rs ``CardDb::table_text``: a build from a
    checkout reads that table's file under the checkout's data/derived/ when it is there, and
    otherwise, like a wheel built elsewhere, the copy compiled in (``protocol.CARD_TABLES``)."""
    if _core is None:
        return None, None
    _, name, const = CARD_TABLES.get(
        arm if arm is not None else card_table_arm(), ("", "cards.json", "EMBEDDED_CARDS_JSON")
    )
    derived = _checkout_derived_dir()
    if derived is not None and (derived / name).is_file():
        return (derived / name).resolve(), None
    text = getattr(_core, const, None) if const else None
    return None, text if isinstance(text, str) and text else None


def embedded_card_table(arm: str | None = None) -> str | None:
    """The copy of card table ``arm`` (the ledger's when None) compiled into the engine, when
    that copy is what the engine reads; else None (``engine_card_table``)."""
    return engine_card_table(arm)[1]


@functools.cache
def embedded_cards_stamp(text: str) -> tuple[str, str]:
    """(FNV-1a 64 of the compiled table's bytes, its ``provenance.vintage``), once per process."""
    provenance = json.loads(text).get("provenance")
    vintage = provenance.get("vintage", "unknown") if isinstance(provenance, dict) else "unknown"
    return fnv1a64(text.encode("utf-8")), str(vintage)


# (path, size, mtime_ns) -> (FNV-1a 64, vintage). The hash is pure Python and costs
# about half a second on a full card table, so it is paid once per version of a file.
_CARDS_JSON_STAMPS: dict[tuple[str, int, int], tuple[str, str]] = {}


def cards_json_stamp(path: Path) -> tuple[str, str]:
    """(FNV-1a 64 of the file's bytes, its ``provenance.vintage``), hashed once per version.

    The hash is ``protocol.fnv1a64`` over the raw bytes, the one RoyaleSim's replay
    fixtures record as ``cards_json_fnv1a64``. Keyed on size and modification time, so
    a regenerated file is hashed again and an unchanged one is not.
    """
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _CARDS_JSON_STAMPS:
        _CARDS_JSON_STAMPS[key] = (fnv1a64(path.read_bytes()), derived_cards_vintage(path))
    return _CARDS_JSON_STAMPS[key]


# FNV-1a 64 of a card table -> ``_buff_rows`` of it.
_BUFF_ROWS: dict[str, tuple[dict[str, int | None], dict[str, dict[int, bool]]]] = {}
# Where a record hangs a buff for its ``buff_time_ms`` (a projectile's hit, an area's).
_TIMED_BUFF_KEYS = ("buff", "target_buff")
# An area with one of these (a HitSpeed of 0 too) hangs its buff again while it lasts, or cuts
# its time short.
_RENEWING_AREA_KEYS = (
    "hit_speed_ms", "hit_speed_offset_ms", "cap_buff_time_to_area_effect_time", "controls_buff"
)


def _ms(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _renews(record: dict[str, Any]) -> bool:
    values = [record.get(k) for k in _RENEWING_AREA_KEYS]
    return any(v is not None and v is not False for v in values)


def _buff_rows(
    fnv: str, text: str
) -> tuple[dict[str, int | None], dict[str, dict[int, bool]]]:
    """Every buff row of a card table by name: (its SpawnSpeedMultiplier column, 0 when blank,
    or None for a name the table gives two different columns; the times the table hangs it
    for). Rows are written out wherever a record hangs them, so the whole table is read, once
    per table (``fnv``, its hash).

    The times, ``{ms: once}``: where a record hangs the buff as a hit's ``target_buff`` or an
    area's ``buff`` beside a ``buff_time_ms``, that time, once True unless the area hangs it
    again every HitSpeed or caps it to its own life (``_RENEWING_AREA_KEYS``); anywhere else
    every ms value of that record, once False. A time is once only if every record giving it
    is."""
    if fnv in _BUFF_ROWS:
        return _BUFF_ROWS[fnv]
    table = json.loads(text)
    found: dict[str, set[int]] = {}
    times: dict[str, dict[int, bool]] = {}
    todo: list[Any] = [table]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            name = node.get("name")
            if isinstance(name, str) and "spawn_speed_multiplier_raw" in node:
                found.setdefault(name, set()).add(int(node["spawn_speed_multiplier_raw"] or 0))
            for key, child in node.items():
                if not (isinstance(child, dict) and "spawn_speed_multiplier_raw" in child):
                    continue
                if not isinstance(child.get("name"), str):
                    continue
                hung = times.setdefault(child["name"], {})
                if key in _TIMED_BUFF_KEYS and _ms(node.get("buff_time_ms")):
                    once = not _renews(node)
                    t = int(node["buff_time_ms"])
                    hung[t] = hung.get(t, True) and once
                else:
                    for k, v in node.items():
                        if k.endswith("_ms") and _ms(v):
                            hung[int(v)] = False
            todo.extend(node.values())
        elif isinstance(node, list):
            todo.extend(node)
    columns = {name: next(iter(v)) if len(v) == 1 else None for name, v in found.items()}
    _BUFF_ROWS[fnv] = (columns, times)
    return _BUFF_ROWS[fnv]


def _card_table(fnv: str, vintage: str, source: str) -> dict[str, str]:
    return {"cards_json_fnv1a64": fnv, "cards_vintage": vintage, "cards_json_hash_source": source}


def _engine_card_hash(battle: Any) -> str | None:
    """The card-table hash the engine itself reports, or None when it reports none."""
    for name in ENGINE_CARD_HASH_NAMES:
        value = getattr(battle, name, None)
        if value is None:
            continue
        value = value() if callable(value) else value
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**64:
            return f"{value:016x}"
        if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{16}", value):
            return value.lower()
        raise RuntimeError(f"the engine's {name} gave {value!r}, not an FNV-1a 64 hash")
    return None


# CardInfo fields that are card DATA -- read from the table both engines are meant
# to be reading. ``hitpoints`` is deliberately absent: it is the engine's card LEVEL,
# a known and intended mechanics difference (tests/test_rust_engine.py's allow-list).
CARD_DATA_FIELDS = ("name", "elixir", "placement", "count", "radius", "flying")


def catalogue_vintage_split(
    rust_cards: Sequence[CardInfo],
    mock_cards: Sequence[CardInfo],
    engine_vintage: str | None = None,
    arm: str | None = None,
) -> str | None:
    """Why the two engines are reading DIFFERENT card tables, or None.

    DECIDED BY THE TABLE, NOT BY THE ROWS. The card table the engine runs (``arm``, its
    ``cards.CARD_TABLE``, the ledger's when None) names the table it is
    (``provenance.vintage``, or ``engine_vintage`` when given). Only client15535's file,
    cards.json, can hold the table MockEngine reads, so a comparison builds its RustEngine
    with ``calibration_overrides={"cards.CARD_TABLE": "client15535"}`` and passes that arm.
    When it is the table
    extracted from MockEngine's own pack (``RAW_CARD_PACK_TABLE_VINTAGE``), the two read
    the same data, and any row difference is a defect in an engine or in this adapter,
    which builds the rows: None is returned and the caller's comparison FAILS on it.
    Until 2026-09-27 a row difference alone meant "different tables", so an adapter bug
    in one of these fields (a radius scaled in Python) read as a table split and skipped.

    Under client15535 the compiled engine reads data/derived/cards.json from the RoyaleSim
    checkout it was built in, each time an engine is constructed; MockEngine reads the raw
    CSVs under ``data_dir()``, every time. In a public checkout that is built there, the two are
    the same vintage by construction: the newer client packs are not redistributed, so
    the extractor can only produce the tracked table, and any difference here is then a
    real defect. On a machine that HAS a newer pack and regenerated cards.json from it,
    the two are simply different tables and every cross-engine comparison is measuring
    the data rather than the engines.

    THE TWO HALVES ARE READ FROM DIFFERENT PLACES, which is the part that catches people
    out. Pointing ``ROYALESIM_DATA_DIR`` at a 2018 data directory moves MockEngine's half
    and does not move the engine's at all -- measured: with a pure 2018 data dir the
    extension still reported 95 cards and Goblins at 4, because it went on reading the
    cards.json of the checkout it was built in. Regenerating THAT file moves the engine's
    half at once, with no rebuild. So build in the checkout whose data you want.
    ``stale_build_differences`` does not cover this: it compares calibration.json and
    arena.json, the two files compiled in, and the skip is what handles the catalogue.
    ``RustEngine.card_table_stamp`` names the table an engine actually read.

    THAT IS OBSERVED, NOT PREDICTED. A clean clone of the four repos, its data generated
    from the tracked 2018 tables and royalesim built in it, runs the tests this function
    guards: 96 passed, 0 skipped, so the two engines agree over the shared card set and
    the contract holds. On a machine that also holds a private client pack they skip
    instead, which is this function working rather than the contract going unchecked.

    Returned as a ready reason string so a test can skip on it and SAY SO. A skip is
    not a pass: the comparison that skipped still has to run somewhere.
    """
    if len(rust_cards) != len(mock_cards):
        # STOP HERE. The rows are compared position-wise, so two catalogues of
        # different SCOPE produce field differences that read as data corruption:
        # card 3 against card 3 gives "name: MiniPekka Pekka/MiniPekka", which is not
        # a claim about MiniPekka and has sent at least one reader hunting a data bug
        # that was not there. Different lengths mean the two engines were built over
        # different card SETS, which is a caller error, not a vintage split.
        return (
            f"the two engines hold different NUMBERS of cards, {len(rust_cards)} and "
            f"{len(mock_cards)}, so they were built over different card sets rather "
            f"than different tables. Construct both over the same names -- "
            f"RustEngine(card_names=...) and MockEngine(card_names=...) -- and this "
            f"comparison measures the engines. Comparing the two DEFAULT catalogues is "
            f"not a vintage check: MockEngine ships a thin slice and RustEngine's "
            f"default is every registered card in the table."
        )
    engine_cards, compiled = engine_card_table(arm)
    if engine_vintage is not None:
        vintage = engine_vintage
    elif compiled is not None:
        vintage = embedded_cards_stamp(compiled)[1]
    else:
        vintage = derived_cards_vintage(engine_cards)
    if vintage == RAW_CARD_PACK_TABLE_VINTAGE:
        return None
    differences: dict[str, list[str]] = {}
    for a, b in zip(rust_cards, mock_cards, strict=True):
        for field in CARD_DATA_FIELDS:
            if getattr(a, field) != getattr(b, field):
                differences.setdefault(field, []).append(
                    f"{b.name} {getattr(a, field)}/{getattr(b, field)}"
                )
    if not differences:
        return None
    detail = "; ".join(f"{f}: {', '.join(v[:4])}" for f, v in sorted(differences.items()))
    if compiled is not None:
        where = (
            "this engine reads the card table compiled into it (a wheel built elsewhere), "
            "so only an engine built in a RoyaleSim checkout whose "
            "data/derived/cards.json is the 2018 table, running cards.CARD_TABLE = "
            "client15535, can run it"
        )
    else:
        where = (
            f"it reads {engine_cards or 'its table'} in the RoyaleSim checkout it was built "
            "in, each time one is constructed, and ROYALESIM_DATA_DIR does not move it. "
            "Under cards.CARD_TABLE = client15535 it reads data/derived/cards.json there: "
            "regenerate that file with `python tools/extract_cards.py --vintage 2018 --out "
            "data/derived/cards.json`; no rebuild is needed"
        )
    return (
        "the two engines are reading different card tables, so this comparison would "
        "measure the DATA and not the engines. A SKIP IS NOT A PASS -- to run it, the "
        f"engine's card table has to be the 2018 table: {where}. The engine's table "
        f"{vintage!r} vs MockEngine's {RAW_CARD_PACK!r}. "
        f"Differences (rust/mock) -- {detail}"
    )


def _derive_slot_of_k(arena: Arena) -> list[list[int]]:
    """[team][engine tower k] -> TowerSlot, by matching tower centres.

    Engine k is (king, left-lane princess, right-lane princess) for BOTH teams;
    protocol slots are own-frame. Matching positions makes the rotation
    convention a measured fact of the two codebases instead of a typed table.
    """
    assert _core is not None
    rust = _core.Battle.tower_positions()
    table = []
    for team in TEAMS:
        named = {tuple(arena.king_centers[team]): int(TowerSlot.KING)}
        for slot in (TowerSlot.LEFT, TowerSlot.RIGHT):
            named[tuple(arena.princess_centers[team][slot - 1])] = int(slot)
        row = []
        for k, pos in enumerate(rust[team]):
            if tuple(pos) not in named:
                raise RuntimeError(
                    f"Rust tower {k} of team {team} at {pos} matches no protocol tower "
                    f"centre {sorted(named)}: the engines disagree on tower geometry"
                )
            row.append(named[tuple(pos)])
        if sorted(row) != [0, 1, 2]:
            raise RuntimeError(f"tower slot table for team {team} is not a bijection: {row}")
        table.append(row)
    return table


def territory_differences(
    battle: Any, rules: DeployRules, arena: Arena, slot_of_k: list[list[int]]
) -> list[str]:
    """What differs between the compiled engine's troop territory and ``rules``.

    Reads the numbers the ENGINE holds (``Battle.tower_no_deploy_rects``, engine
    tower k order, mapped to protocol slots through ``slot_of_k``), never the
    adapter's own copy: a check that compares the Python rules with themselves
    cannot fail.
    """
    assert _core is not None
    diffs = []
    if rules.territory_model != _core.TERRITORY_MODEL:
        diffs.append(
            f"territory model: engine {_core.TERRITORY_MODEL!r}, rules {rules.territory_model!r}"
        )
    engine_rects = battle.tower_no_deploy_rects()
    for team in TEAMS:
        want = rules.tower_rects(arena, team)
        for k, rect in enumerate(engine_rects[team]):
            slot = slot_of_k[team][k]
            if tuple(rect) != want[slot]:
                diffs.append(
                    f"team {team} {TowerSlot(slot).name} NoDeploySize rect: engine "
                    f"{tuple(rect)}, rules {want[slot]}"
                )
    return diffs


class RustEngine:
    """Deterministic Rust battle engine behind ``protocol.Engine``."""

    def __init__(
        self,
        calibration: Calibration | None = None,
        card_names: Sequence[str] | None = None,
        arena_path: Path | None = None,
        path_search: str | None = None,
        ground_y_clamp: str | None = None,
        ground_deploy_point: str | None = None,
        calibration_overrides: Mapping[str, Any] | None = None,
        tap_snap: str | None = None,
        command_delay_ticks: int | tuple[int, int] = 0,
    ) -> None:
        """``path_search``: None = the ledger's ``pathfinding.PATH_SEARCH`` (the game's own
        search, measured on client 16.402, which is NOT seat-symmetric:
        rotated twins can take different equal-cost routes, as in the real game).
        ``"trace_fitted_astar"`` selects the frame-planned arm whose routes are exact
        rotations -- and the fixed-distance knockback with it (the shipped
        ``knockback.DISPLACEMENT_LAW`` ladder, client16402, has two absolute-frame points
        like the search: the zero-vector direction and the water resolution's tie); the
        rotation-mirror tests run under it so they keep measuring the symmetry of everything
        else.

        ``ground_y_clamp``: None = the ledger's ``formation.GROUND_Y_CLAMP`` (the game's own
        deploy column range, ``client16635_deploy_column_range_own_buildings`` from royalesim
        0.1.59, measured per side and DELIBERATELY not the rotation of itself -- the range is a
        native unit tighter at the river and half a row shorter at the back edge).
        ``deploy_column_range_own_frame``
        is the seat-symmetric arm; ``none`` disables the clamp. It does NOT ride along with
        ``path_search``: the three knockback keys do, but the clamp is independent, so
        ``SymmetricRustEngine`` asks for it by name.

        ``ground_deploy_point``: None = the ledger's ``formation.GROUND_DEPLOY_POINT``
        (``client16402_one_unit``, the game's own, measured): a GROUND summon's ring is
        laid on a point one native unit off the point the tap resolves to (its tile centre
        under placement.TAP_SNAP) -- in x when the tap is on the
        arena's LEFT half, either seat, and in y when the owner is side 1, either half.
        A FLYING summon's ring is laid on the tap itself. Two offsets keyed two
        different ways, so the shipped arm is neither seat-symmetric nor frame-symmetric.
        ``none`` lays every ring on the tap. Like the clamp it is independent of
        ``path_search`` and has to be asked for by name.

        ``tap_snap``: None = the ledger's ``placement.TAP_SNAP``. ``"none"`` judges a troop's
        body at its tap, the seat-symmetric arm (``SymmetricRustEngine`` asks for it). Passed to
        the core's own keyword, which an engine before RoyaleSim 6909b6f lacks: then it is
        refused here. The mask follows it, as it follows ``OVERRIDE_FOLLOWED``.

        ``calibration_overrides``: ledger key -> value, as ``data/calibration.json`` writes
        it (``{"targeting.FIRST_TOWER_PICK": "current_x"}``). The core runs the battle with
        those arms instead of the shipped ones and refuses a key or arm it does not have.
        ``config()`` and every trace recorded from this engine carry them, because an
        overridden engine plays other battles from the same build. A key the mask follows
        (``OVERRIDE_FOLLOWED``: the six placement keys of the relocation rule and the two
        clamps, placement.ILLEGAL_TROOP_TAP and spells.ILLEGAL_SPELL_TAP) is applied to this
        engine's own calibration too, so
        ``rules()`` -- what the mask reads -- state the arm the core runs. Any other key the
        mask's rules read is refused, and so are the ``match`` and ``time`` sections, which
        this package reads elsewhere (the elixir law, the clock): the core would run one
        value and the mask or the observation another."""
        if _core is None:
            raise ImportError(CORE_IMPORT_ERROR)
        self.calibration_overrides: dict[str, Any] = dict(calibration_overrides or {})
        read_here = sorted(
            k
            for k in self.calibration_overrides
            if k.split(".", 1)[0] in OVERRIDE_READ_HERE and k not in OVERRIDE_CORE_ONLY
        )
        if read_here:
            raise ValueError(
                f"calibration_overrides {read_here}: this package reads those keys from the "
                "ledger itself (the elixir law, the clock), so the engine would run one value "
                "and the observation another"
            )
        cal = calibration or default_calibration()
        diffs = stale_build_differences(cal, arena_path)
        if diffs:
            raise RuntimeError(
                "royalesim was built against different data; rebuild with "
                "`maturin develop --release`:\n  " + "\n  ".join(diffs)
            )
        # RoyaleGym's own arms (``GYM_ARMS``), which run as overrides do; the caller's win.
        self.gym_arms: dict[str, str] = gym_arms(cal.raw, self.calibration_overrides)
        run = {**self.gym_arms, **self.calibration_overrides}
        # After the stale-build check, which compares the LEDGER with the build. A key the
        # ledger lacks is left to the core, whose refusal names it.
        for key, value in run.items():
            section, _, name = key.partition(".")
            if key in OVERRIDE_FOLLOWED and name in cal.raw.get(section, {}):
                cal = cal.with_override(key, value)
        if tap_snap is not None:
            if not battle_takes("tap_snap"):
                raise ValueError(
                    f"tap_snap={tap_snap!r}: this engine's Battle has no tap_snap keyword "
                    "(RoyaleSim 6909b6f adds it)"
                )
            if "TAP_SNAP" in cal.raw.get("placement", {}):
                cal = cal.with_override("placement.TAP_SNAP", tap_snap)
        self.calibration = cal
        recorded = _ReadRecorder(cal.raw)
        self._arena = Arena.load(recorded, arena_path)
        self._rules = DeployRules.load(recorded)
        unfollowed = sorted(
            k
            for k in self.calibration_overrides
            if k in recorded.read and k not in OVERRIDE_FOLLOWED
        )
        if unfollowed:
            raise ValueError(
                f"calibration_overrides {unfollowed}: the action mask's rules read those keys "
                f"and follow only {sorted(OVERRIDE_FOLLOWED)}, so the core would run one arm "
                "and the mask judge another"
            )
        self.slot_of_k = _derive_slot_of_k(self._arena)
        self.path_search = path_search
        self.ground_y_clamp = ground_y_clamp
        self.ground_deploy_point = ground_deploy_point
        # The card table is read by the Battle below: the one its cards.CARD_TABLE names, from
        # its file in the checkout the engine was built in, or from the copy compiled into a
        # wheel built elsewhere, which reads no file (module doc, ``engine_card_table``).
        # Stamped from disk on both sides of that read unless the engine reports it.
        self.card_table_arm = str(run.get("cards.CARD_TABLE", card_table_arm(self.calibration)))
        table_file, self.embedded_cards = engine_card_table(self.card_table_arm)
        self.cards_json_path: Path | None
        if self.embedded_cards is not None:
            self.cards_json_path, self.cards_json_found_by = None, "embedded"
        elif table_file is not None:
            self.cards_json_path, self.cards_json_found_by = table_file, "build checkout"
        else:
            self.cards_json_path, self.cards_json_found_by = engine_cards_json_path()
        from_engine = any(hasattr(_core.Battle, n) for n in ENGINE_CARD_HASH_NAMES)
        before = None if from_engine or self.embedded_cards else self._disk_stamp()
        # By keyword and only when there are any: a build older than the core's keyword
        # still constructs a battle that overrides nothing.
        overrides: dict[str, Any] = (
            {"calibration_overrides": {k: json.dumps(v) for k, v in run.items()}}
            if run
            else {}
        )
        self.tap_snap = tap_snap
        if tap_snap is not None:
            overrides["tap_snap"] = tap_snap
        battle_args = (
            list(card_names) if card_names is not None else None,
            self.slot_of_k,
            path_search,
            ground_y_clamp,
            ground_deploy_point,
        )
        self._battle = _core.Battle(*battle_args, **overrides)
        self.command_delay_ticks: tuple[int, int] = (0, 0)
        self.set_command_delay_ticks(command_delay_ticks)
        self._card_table = self._stamp_card_table(before)
        terr = territory_differences(self._battle, self._rules, self._arena, self.slot_of_k)
        if terr:
            read = (
                "the card table compiled into it"
                if self.cards_json_path is None
                else f"{self.cards_json_path} in the checkout it was built in"
            )
            raise RuntimeError(
                "the Rust engine and the action mask disagree on troop territory. The "
                f"engine read {read}; the mask reads the ledger's table under data_dir() "
                f"({card_table_path(card_table_arm(self.calibration))}). Make them agree: "
                "point ROYALESIM_DATA_DIR at that checkout's data/ folder, or build the "
                "engine in the checkout whose data you want:\n  " + "\n  ".join(terr)
            )
        self.card_level: int = self._battle.card_level()
        rows = json.loads(self._battle.catalogue_json())
        unknown = sorted({row[1] for row in rows} - set(_PLACEMENT_OF_KIND))
        if unknown:
            raise RuntimeError(
                f"the Rust catalogue uses kind codes {unknown} this adapter has no "
                "protocol Placement for (py.rs kind_code)"
            )
        # A catalogue row is positional and may GROW: the core appends a column rather
        # than rekeying the row, because this is decoded per battle. The columns this
        # adapter reads by position must still be the engine's first ones, by NAME, and a
        # later column is found by its name; an unknown one is ignored, which is what lets
        # an engine built with a newer column load here.
        fields = list(getattr(_core, "CATALOGUE_FIELDS", ()))
        if fields and fields[: len(CATALOGUE_PREFIX)] != list(CATALOGUE_PREFIX):
            raise RuntimeError(
                f"the Rust catalogue's columns begin {fields[: len(CATALOGUE_PREFIX)]}, and "
                f"this adapter reads them by position as {list(CATALOGUE_PREFIX)}"
            )
        kind_at = fields.index("card_kind") if "card_kind" in fields else None
        champion_at = fields.index("champion") if "champion" in fields else None
        evo_at = fields.index("evo_cycle") if "evo_cycle" in fields else None

        def champion(row: list) -> bool:
            if champion_at is not None and len(row) > champion_at:
                return bool(row[champion_at])
            return row[0] in CHAMPIONS_BEFORE_THE_COLUMN

        self._cards = [
            CardInfo(
                card_id=cid,
                name=row[0],
                elixir=row[2],
                placement=int(_PLACEMENT_OF_KIND[row[1]]),
                count=row[3],
                radius=row[4],
                flying=row[5],
                hitpoints=row[6],
                footprint_tiles=row[7] if len(row) > 7 else None,
                card_kind=row[kind_at] if kind_at is not None and len(row) > kind_at else None,
                champion=champion(row),
                evo_cycle=int(row[evo_at]) if evo_at is not None and len(row) > evo_at else None,
            )
            for cid, row in enumerate(rows)
        ]
        bad_kinds = sorted({c.card_kind for c in self._cards} - {None, *CARD_KINDS})
        if bad_kinds:
            raise RuntimeError(
                f"the Rust catalogue states card kinds {bad_kinds} this adapter lacks"
            )
        # A REASON NAME WITH NO STATUS IS REFUSED HERE, NOT WHEN IT FIRES. Mapped to None,
        # it raises in ``_status`` on the first deploy the rule refuses, which can be hours
        # into a training run: a Mirror played before any other card is the first time an
        # engine that exports NOTHING_TO_MIRROR would say it. Refusing at construction
        # costs one failed start, and it names the member to add.
        unnamed = [
            n
            for n in _core.DEPLOY_REASONS
            if n not in DeployStatus.__members__ and n not in _UNMAPPED_REASONS
        ]
        if unnamed:
            raise RuntimeError(
                f"the engine exports deploy reasons {unnamed} that protocol.DeployStatus "
                "has no member for, so a deploy it refuses for one of them could not be "
                "reported. Add each as a DeployStatus member with the next free value "
                "(values are stored in traces: append, never renumber)."
            )
        self._status_of_reason: list[int | None] = [
            int(DeployStatus[n]) if n in DeployStatus.__members__ else None
            for n in _core.DEPLOY_REASONS
        ]
        #: Which positional layouts were checked against the engine's own export, by name.
        #: False means the engine exports no field list, so that layout is TRUSTED, not
        #: verified -- see ``check_field_order``.
        self.field_order_checked = check_field_order(_core)
        self._decode_state = msgspec.json.Decoder(BattleState)
        # Whether ``state`` asks for the engine's extra unit values (``set_entity_extras``).
        self._entity_extras = False
        # The decoder of the engine's whole export, while ``state`` asks for it
        # (``set_state_extras``), else None.
        self._decode_extras: msgspec.json.Decoder[BattleExtraState] | None = None
        self._reset_called = False
        # Each side's (deck, forms) from the last reset, for an engine whose state does not
        # carry them (before royalesim 0.1.9). None after load_state: that battle's setup was
        # never seen here, and a stale deck would be a wrong answer, not a missing one.
        self._setup_cards: list[tuple[list[int], list[int]]] | None = None
        #: Whether the last step's results carried the engine's RESOLVED deploy
        #: position, or fell back to the command. None until something is stepped.
        #: A consumer that treats DeployResult.x,y as a place should read this and
        #: refuse rather than be handed a tap that looks like a landing.
        self.reports_resolved_position: bool | None = None
        #: Ability buttons per side, the engine's own count: the parser, the observation
        #: and ``_wire`` read this, so a build that adds a button (the champion's, the
        #: third) is pressable without a gym change.
        self.ability_button_count = int(getattr(_core, "ABILITY_BUTTONS", ABILITY_BUTTONS))
        # A SPELL WITH A TROOP'S DEPLOY RULE. Kind code 3 is every spell that takes a troop's
        # territory, and the core refuses some of those on a building (Heal) and not others
        # (the Log); the catalogue does not say which, so the mask offered Heal on the
        # seat's own crown towers and a training run stopped on the refusal. Asked of the
        # core, once per catalogue (``troop_ruled_spells``): each such spell gets a troop's
        # placement, which is the code RoyaleSim's next build gives it, where this finds
        # nothing to change. Its card_kind stays SPELL, so the troop-only laws skip it.
        ruled = troop_ruled_spells(self, battle_args, overrides)
        if ruled:
            self._cards = [
                msgspec.structs.replace(c, placement=int(Placement.TROOP)) if c.name in ruled else c
                for c in self._cards
            ]
        # NO-DEPLOY GROUND AND THE CARD TABLE. From royalesim 0.1.72 the ledger ships
        # placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS open and the core plays it on the tables of
        # client 16.635 and newer only; before, an override opened it on every table. The ledger
        # says neither, so the core is asked (``rolling_spells_refused_no_deploy``), and where it
        # refuses, the rules say refuse: the arm the core runs.
        if self._rules.rolling_skips_no_deploy and rolling_spells_refused_no_deploy(
            self, battle_args, overrides
        ):
            self._rules = msgspec.structs.replace(
                self._rules, spell_as_deploy_no_deploy_cells=NO_DEPLOY_REFUSED
            )
        # A CARD THAT TRAVELS UNDER GROUND (the Miner, the Goblin Drill) goes down anywhere
        # on land, and RoyaleSim up to 244c893 reports it under its kind's code, 0 or 1,
        # which would mask it into a troop's or a building's territory. Asked of the core,
        # once per catalogue (``tunnelling_cards``): each gets code 5, TUNNEL, which is
        # the code RoyaleSim gives it once this package maps 5, where this finds nothing.
        tunnels = tunnelling_cards(self, battle_args, overrides)
        if tunnels:
            self._cards = [
                msgspec.structs.replace(c, placement=int(Placement.TUNNEL))
                if c.name in tunnels
                else c
                for c in self._cards
            ]

    # ------------------------------------------------------------ protocol

    def cards(self) -> Sequence[CardInfo]:
        return self._cards

    def unit_types(self) -> list[str] | None:
        """The unit-type vocabulary ``EntityState.unit_type`` indexes: every unit name the
        loaded card table can put on the board, sorted by name (``Battle.unit_types_json``,
        royalesim 0.1.17 on). None from an engine that does not say unit types."""
        fn = getattr(self._battle, "unit_types_json", None)
        return None if fn is None else [str(n) for n in json.loads(fn())]

    def buff_kinds(self) -> list[str] | None:
        """The buff-kind vocabulary: every name an ``EntityState.buffs`` entry can carry under the
        loaded card table, sorted (``Battle.buff_kinds_json``, royalesim 0.1.53 on). A name can be
        a '|' group of buff rows the engine treats alike (identical values and death unit in the
        table, and from royalesim 0.1.67 named alike by every ignore list): split it for the rows.
        None from an engine that does not say."""
        fn = getattr(self._battle, "buff_kinds_json", None)
        return None if fn is None else [str(n) for n in json.loads(fn())]

    def buff_spawn_speeds(self) -> dict[str, int | None] | None:
        """Each buff kind's SpawnSpeedMultiplier column, raw per cent (130 for a Rage, -30 for an
        Ice Wizard's slow, 0 when blank), by the name an ``EntityState.buffs`` entry carries
        (``buff_kinds``). Under royalesim 0.1.69's economy.PRODUCTION_SPAWN_SPEED = buffed an
        Elixir Collector's payout timer runs at it (``obs.MatchMemory.count_income``). The
        engine names a unit's buffs and not their columns, so they are read by name from the
        card table it runs, the bytes ``card_table_stamp`` hashed. A '|' group's rows are one
        row to the engine, so they share one column. None for a kind the table gives no single
        column for (a row the engine makes itself, such as a hero's own); and None in place of
        the whole when the engine does not list its buff kinds or its table cannot be read."""
        rows = self._buff_rows()
        if rows is None:
            return None
        kinds, (columns, _) = rows
        out: dict[str, int | None] = {}
        for kind in kinds:
            found = {columns.get(name) for name in kind.split("|")}
            out[kind] = found.pop() if len(found) == 1 else None
        return out

    def buff_times(self) -> dict[str, dict[int, bool]] | None:
        """The times, ms, each buff kind is hung for, by the name an ``EntityState.buffs`` entry
        carries (``buff_kinds``), read from the card table it runs as ``buff_spawn_speeds`` is:
        ``{ms: once}``, once True where every record of the table that hangs one of the kind's
        rows for that time hangs it a single time (a projectile's hit, such as an Ice Wizard's
        shot, 2500, or a Snowball, 3000; an area that hits once, such as a Freeze spell, 3500 on
        the 16.635 table) and False where one may hang it again while it lasts (an area that
        hits every HitSpeed, such as a Rage, or caps the time to its own life) or names it with
        other times (every ms value such a record holds is listed, once False). A time is once
        only where every record giving it is, over all of a '|' group's rows: on the 16.635
        table a Zap's 500 is False, as the evolved Zap's area (a HitSpeed of 0), the Hero
        Electro Wizard's hit and the evolved Electro Giant's reflected attack hang its ZapFreeze
        row for 500 too. A buff seen with ``ms`` left landed
        ``(t - ms) / tick_ms`` ticks before for one of them: ``obs.MatchMemory.count_income``
        dates a buff that lands between two observations by it. An empty map for a kind no
        record hangs (a row the engine makes itself); None in place of the whole as for
        ``buff_spawn_speeds``."""
        rows = self._buff_rows()
        if rows is None:
            return None
        kinds, (_, times) = rows
        out: dict[str, dict[int, bool]] = {}
        for kind in kinds:
            merged: dict[int, bool] = {}
            for name in kind.split("|"):
                for t, once in times.get(name, {}).items():
                    merged[t] = merged.get(t, True) and once
            out[kind] = dict(sorted(merged.items()))
        return out

    def _buff_rows(
        self,
    ) -> tuple[list[str], tuple[dict[str, int | None], dict[str, dict[int, bool]]]] | None:
        """(``buff_kinds``, ``_buff_rows`` of the card table this engine runs), or None when the
        engine does not list its buff kinds or the table cannot be read."""
        kinds = self.buff_kinds()
        fnv = self._card_table["cards_json_fnv1a64"]
        if kinds is None or not fnv:
            return None
        rows = _BUFF_ROWS.get(fnv)
        if rows is None:
            text = self._card_table_text(fnv)
            if text is None:
                return None
            rows = _buff_rows(fnv, text)
        return kinds, rows

    def _card_table_text(self, fnv: str) -> str | None:
        """The card table this engine runs, as text, if its bytes hash to ``fnv``: the copy
        compiled in, or the file it read, unchanged since. None otherwise."""
        if self.embedded_cards is not None:
            ok = embedded_cards_stamp(self.embedded_cards)[0] == fnv
            return self.embedded_cards if ok else None
        path = self.cards_json_path
        if path is None or not path.is_file() or cards_json_stamp(path)[0] != fnv:
            return None
        text = path.read_text(encoding="utf-8")
        return text if cards_json_stamp(path)[0] == fnv else None

    def set_entity_extras(self, on: bool = True) -> None:
        """Ask for the engine's extra unit values in every ``state()`` from now on, or stop:
        ``EntityState`` spawn_ms .. jumping (``protocol.ENTITY_EXTRA_FIELDS``, royalesim 0.1.53
        on) and spawn_speed_pct (0.1.71 on; -1 from an older engine). Off by default, when they
        read -1, "not said". ``EntityListObsBuilder(
        unit_extras=True)`` turns it on when it binds. Refuses an engine that has none.

        royalesim has one switch for all it can add, so from 0.1.73 on, which adds far more than
        these eight, a state asked for them takes about twice as long to read as it did on 0.1.72.
        The values and the observation are the same."""
        if on and getattr(_core, "ENTITY_EXTRA_FIELDS", None) is None:
            raise ValueError(
                "this royalesim sends no extra unit values (ENTITY_EXTRA_FIELDS, royalesim "
                "0.1.53 on). Upgrade royalesim, or leave unit_extras off."
            )
        self._entity_extras = bool(on)

    def set_state_extras(self, on: bool = True) -> None:
        """Ask for EVERYTHING the engine says in every ``state()`` from now on, or stop (royalesim
        0.1.73 on). ``state()`` then returns a ``protocol.BattleExtraState``: each unit's attack,
        spawn, ability and landing clocks, its buffs by their own row names, each projectile's and
        spell's damage, time left and id, the areas on the board that are none of these. Each value
        is in its class in ``protocol``; ``state_extra_codes`` names the codes.

        The same battle and the same plain values either way: only the rows grow, and a state takes
        longer to read, which is why it is off by default. Much of it a player could not see; read
        the note above ``protocol.BuffRow`` before feeding it to a policy that should play fair.
        Refuses an engine that does not send every column ``protocol`` names."""
        if on:
            check_extra_layouts(_core)
        self._decode_extras = msgspec.json.Decoder(BattleExtraState) if on else None

    def state_extra_codes(self) -> dict[str, list[str]]:
        """What each code in the engine's whole export means (``set_state_extras``): per coded
        column, the names its value indexes. ``kind`` is ``projectile_kind`` for a projectile and
        ``area_kind`` for an area. Only the lists this engine has; {} before royalesim 0.1.73."""
        return {
            column: [str(n) for n in getattr(_core, export)]
            for column, export in EXTRA_CODE_LISTS.items()
            if hasattr(_core, export)
        }

    def unit_bases(self) -> list[str] | None:
        """Per entry of ``unit_types()``, the unit it is a version of, or itself: every plain
        Skeleton reads "Skeleton" whichever card made it, and an evolution's or a hero's unit the
        plain card's (``Battle.unit_bases_json``, royalesim 0.1.73 on). None from an engine that
        does not say."""
        fn = getattr(self._battle, "unit_bases_json", None)
        return None if fn is None else [str(n) for n in json.loads(fn())]

    def unit_mana(self) -> dict[str, tuple[int, int, int, int]] | None:
        """What each unit type pays, as the loaded card table says: {unit type name: (one payout,
        ms between payouts, to its own side when it dies, to the other side when it dies)}, the
        three payouts in thousandths of an elixir (``Battle.unit_mana_json``, royalesim 0.1.43
        on). Only the unit types that pay something are listed: the Elixir Collector, the Elixir
        Golem's pieces. None from an engine that does not say. ``obs.MatchMemory.count_income``
        counts them."""
        fn = getattr(self._battle, "unit_mana_json", None)
        if fn is None:
            return None
        rows = json.loads(fn())
        return {str(name): tuple(int(v) for v in row) for name, row in rows.items()}  # type: ignore[misc]

    def status_bits(self) -> list[str] | None:
        """The engine's names for the ``EntityState.status_flags`` bits it sets, name ``k`` for
        bit ``1 << k`` (``royalesim.STATUS_BITS``, 0.1.20 on). None from an engine that does
        not list them: which of the higher bits it sets is then not said."""
        names = getattr(_core, "STATUS_BITS", None)
        return None if names is None else [str(n) for n in names]

    def arena(self) -> Arena:
        return self._arena

    def rules(self) -> DeployRules:
        return self._rules

    def set_command_delay_ticks(self, delay: int | tuple[int, int]) -> None:
        """THE COMMAND DELAY, in ticks, from the next ``reset`` on: an int for both seats, or
        (Blue, Red). A play or press accepted on tick T runs on T + delay, checked again in
        full then; until it runs the bar is unspent and a card or button with a command
        waiting refuses another (CARD_PENDING). Under match.DELAYED_PLAY_HAND = cycles_at_run
        the card stays in hand until then; under client16635_cycles_at_touch (royalesim
        0.1.60, the client's) it leaves at its touch, so another card can be played while it
        waits. 0, the default, runs every command at once. The live client's is measured at
        21-22 ticks (RoyaleSim df69520).

        A delay above 0 needs an engine that has it and can name its refusal: refused here,
        not at the first refused command."""
        pair = (delay, delay) if isinstance(delay, int) else tuple(delay)
        if len(pair) != 2 or any(not isinstance(d, int) or d < 0 for d in pair):
            raise ValueError(
                f"command_delay_ticks must be ticks >= 0, one or (blue, red): {delay!r}"
            )
        if pair != (0, 0):
            if not hasattr(self._battle, "set_command_delay_ticks"):
                raise NotImplementedError(
                    "this RoyaleSim build has no command delay (Battle.set_command_delay_ticks, "
                    "RoyaleSim df69520 on)"
                )
            if "CARD_PENDING" not in getattr(_core, "DEPLOY_REASONS", ()):
                raise NotImplementedError(
                    "this RoyaleSim build delays commands but does not name the refusal of a "
                    "card whose command is waiting (DEPLOY_REASONS lacks CARD_PENDING)"
                )
        if hasattr(self._battle, "set_command_delay_ticks"):
            self._battle.set_command_delay_ticks(*pair)
        self.command_delay_ticks = (int(pair[0]), int(pair[1]))

    def unit_hitpoints(self, card_id: int, level: int) -> list[tuple[str, str, int]]:
        """Every unit a play of ``card_id`` at unified ``level`` puts on the board, as the
        engine's (role, unit name, hitpoints) rows: the card's own row first (role "own",
        the unit its catalogue row describes), then each unit it puts down, each at the level
        it takes (roles "second_summon", "spawn", "death_spawn", "release"). The engine's
        rows as they are (RoyaleSim ``Battle.unit_hitpoints``), so a consumer can tell a
        unit's hitpoints at the level it was played at, which the catalogue row gives only
        at the catalogue's level (a Knight: 1766 at 11, 1938 at 12).

        ValueError for an unknown card id or a level the card's ladder lacks, naming it.
        NotImplementedError from an engine build before the rows (RoyaleSim 6909b6f).
        Not part of ``protocol.Engine``: MockEngine has no levels, so a consumer asks for it
        with ``getattr`` and keeps its own rule where it is absent.
        """
        rows = getattr(self._battle, "unit_hitpoints", None)
        if rows is None:
            raise NotImplementedError(
                "this RoyaleSim build does not list the units a card puts down "
                "(Battle.unit_hitpoints, RoyaleSim 6909b6f on)"
            )
        return [(str(r), str(n), int(hp)) for r, n, hp in rows(int(card_id), int(level))]

    def reset(self, seed: int, setup: MatchSetup) -> None:
        """``protocol.validate_setup`` first -- nothing is read into the core, and no
        adapter table is indexed, until the whole setup has passed. See the module doc."""
        validate_setup(self._arena, self._cards, setup)
        levels: dict[str, Any] = {}
        if setup_asks_levels(setup):
            signature = getattr(self._battle.reset, "__text_signature__", "") or ""
            if "tower_levels" not in signature:
                raise NotImplementedError(
                    "this RoyaleSim build has no per-side levels (Battle.reset(levels, "
                    "tower_levels), RoyaleSim 0.1.7 on); MatchSetup.levels and tower_levels "
                    "need it"
                )
            if setup.levels is not None:
                levels["levels"] = [list(map(int, side)) for side in setup.levels]
            if setup.tower_levels is not None:
                levels["tower_levels"] = list(map(int, setup.tower_levels))
        tower_hp = None
        if setup.tower_hp is not None:
            tower_hp = [
                [int(setup.tower_hp[team][self.slot_of_k[team][k]]) for k in range(3)]
                for team in TEAMS
            ]
            if not setup.crowns_from_destroyed_towers and any(
                hp <= 0 for row in tower_hp for hp in row[1:]
            ):
                raise NotImplementedError(
                    "the Rust engine derives crowns from destroyed towers every tick; "
                    "crowns_from_destroyed_towers=False is not supported"
                )
        self._battle.reset(
            int(seed) & (2**64 - 1),
            [list(map(int, d)) for d in setup.decks],
            int(setup.shuffle),
            int(setup.start_tick),
            list(map(int, setup.elixir_milli)) if setup.elixir_milli is not None else None,
            tower_hp,
            [(sp.team, sp.card_id, sp.x, sp.y, sp.hp) for sp in setup.spawns],
            # By keyword and only when set: an engine older than the forms refuses it.
            **({"forms": [list(map(int, f)) for f in setup.forms]} if setup.forms else {}),
            # The same, for per-side levels: only when one is asked for.
            **levels,
        )
        self._reset_called = True
        self._setup_cards = [
            (
                list(map(int, setup.decks[team])),
                list(map(int, setup.forms[team])) if setup.forms else [0] * len(setup.decks[team]),
            )
            for team in TEAMS
        ]

    def check_deploy(self, command: DeployCommand) -> int:
        return self._status(self._battle.check_deploy(*self._wire(command)))

    def building_placement(
        self, team: int, card_name: str, x: int, y: int
    ) -> tuple[int, int, tuple[int, int, int, int]] | None:
        """Where a building tapped at ENGINE-frame ``(x, y)`` would end up, or None.

        ``(centre_x, centre_y, (x0, y0, x1, y1))``, engine frame, subtiles. A tap whose
        box does not fit is not refused: the engine moves the building to the nearest
        place it does fit, so the centre this returns is often not the point tapped.
        None means the tap is refused outright, which a tap outside the arena, on water,
        on a no-deploy cell or outside the card's territory still is.

        This is on the engine because WHERE a building lands is the engine's rule.
        Working it out here would be a second copy of that rule, and the two would part.
        ``action.GridActionParser`` asks it for the ``taps_where_the_building_stays``
        arm, and an engine that cannot answer refuses that arm rather than pretending.
        """
        got = self._battle.building_placement(int(team), str(card_name), int(x), int(y))
        if got is None:
            return None
        cx, cy, box = got
        return int(cx), int(cy), (int(box[0]), int(box[1]), int(box[2]), int(box[3]))

    def step_commands_run(self) -> list[tuple[int, int, str, int, int]] | None:
        """Every delayed command that ran or was dropped during the last ``step``, in run order,
        each ``(tick, team, kind, what, reason)``: kind "deploy" or "ability"; what a play's
        card id, or a press's command slot (HAND_SIZE + button); reason 0 when it ran, else the
        ``DEPLOY_REASONS`` code it was refused with when it came to run. None from a core that
        does not report them (RoyaleSim before 0.1.7)."""
        report = getattr(self._battle, "step_commands_run", None)
        if report is None:
            return None
        return [
            (int(tick), int(team), str(kind), int(what), int(reason))
            for tick, team, kind, what, reason in report()
        ]

    def step_refunds(self) -> list[tuple[int, int, int, int]] | None:
        """Every ability press the engine gave back during the last ``step``, in order, each
        ``(tick, team, card_id, cost)``: a press whose unit died before its effect took place,
        its elixir credited on ``tick`` (as far as the bar's maximum allows), dated as
        ``step_commands_run`` dates a run. None from a core that does not report them."""
        report = getattr(self._battle, "step_refunds", None)
        if report is None:
            return None
        return [
            (int(tick), int(team), int(card), int(cost))
            for tick, team, card, cost in report()
        ]

    def step(self, commands: Sequence[DeployCommand], ticks: int) -> list[DeployResult]:
        if ticks < 0:
            raise ValueError("ticks must be >= 0")
        raw = self._battle.step([self._wire(c) for c in commands], int(ticks))
        # TOLERANT UNPACK. The core's per-command tuple grew two TRAILING elements, the
        # RESOLVED position: where an accepted play was put (snapped, moved off an own body,
        # a building relocated), and the requested point for a refusal. This used to unpack
        # exactly three and so raised `too many values to unpack` against the new core -- on
        # every engine deploy, in every repo, the moment the extension was rebuilt. The
        # trailing shape was chosen so a tolerant reader keeps working; this reader was not one.
        # It is now,
        # in both directions: an older core returning three still works, and the command's
        # own point is the fallback, which is exactly what the field used to hold.
        out = []
        for c, (card_id, reason, tick, *rest) in zip(commands, raw, strict=True):
            resolved = len(rest) >= 2
            x, y = (rest[0], rest[1]) if resolved else (c.x, c.y)
            if not resolved and self.reports_resolved_position is not False:
                # SAID OUT LOUD, ONCE, because the fallback is silently WRONG rather than
                # silently missing. Against an old core these are the tap, and a tap is a
                # full tile or more from the landing on half of accepted building taps
                # (measured: 118 of 234, no small-error tail). A caller reading
                # DeployResult.x as a position would get a plausible number with nothing
                # to distinguish it from a resolved one, and the field's name writes the
                # false sentence for them.
                warnings.warn(
                    "this royalesim core returns no resolved deploy position, so "
                    "DeployResult.x,y are the COMMAND. For a building whose footprint did "
                    "not fit, that is where it was tapped and not where it stands: half of "
                    "accepted Cannon taps relocate, by a full tile or more. Rebuild with "
                    "`maturin develop --release` for the resolved position, or read "
                    "RustEngine.reports_resolved_position before treating x,y as a place.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self.reports_resolved_position = resolved
            out.append(DeployResult(c.team, c.hand_slot, card_id, self._status(reason), tick, x, y))
        return out

    def state(self) -> BattleState:
        battle = self._battle
        full = self._decode_extras
        ask = full is not None or self._entity_extras
        raw = battle.state_json(extra=True) if ask else battle.state_json()
        state = (full or self._decode_state).decode(raw)
        known = self._setup_cards
        if known is not None and not state.players[0].deck:
            state = msgspec.structs.replace(state, players=[
                msgspec.structs.replace(p, deck=list(deck), forms=list(forms))
                for p, (deck, forms) in zip(state.players, known, strict=True)
            ])
        return state

    def save_state(self) -> bytes:
        return bytes(self._battle.save())

    def load_state(self, blob: bytes) -> None:
        self._battle.load(bytes(blob))
        self._reset_called = True
        self._setup_cards = None

    def state_hash(self) -> int:
        return int(self._battle.state_hash())

    # ------------------------------------------------------------ internals

    def _engine_xy(self, x: int, y: int) -> tuple[int, int]:
        """protocol engine frame -> Rust frame. The identity; see the module doc."""
        return x, y

    def _wire(self, c: DeployCommand) -> tuple[int, int, int, int]:
        x, y = self._engine_xy(c.x, c.y)
        # Clamp only what cannot cross into i32/i64 fields; every clamped value is
        # still outside its valid range, so the verdict is unchanged.
        team = c.team if c.team in (BLUE, RED) else 2
        slot = min(max(c.hand_slot, -1), HAND_SIZE + self.ability_button_count)
        lim_x = min(self._arena.width + 1, _I32_MAX)
        lim_y = min(self._arena.height + 1, _I32_MAX)
        return team, slot, min(max(x, -1), lim_x), min(max(y, -1), lim_y)

    def _status(self, reason: int) -> int:
        # A REASON THE ENGINE DID NOT EXPORT IS A VERSION MISMATCH, and it is worth one
        # sentence rather than an IndexError. The table is built from the engine's own
        # DEPLOY_REASONS, so a code past its end means the compiled engine grew a refusal
        # whose NAME was not added to that list -- which happened on 2026-09-23, when a
        # rebuild introduced the deploy lockout and returned reason 13 against 13 exported
        # names. Every consumer deploying before tick 90 died in `list index out of range`,
        # a message that names neither deploys nor lockouts.
        #
        # This REFUSES rather than falling back to a generic "refused". A fallback would let
        # a policy read a verdict this wrapper cannot name, and the whole point of the enum
        # is that a refusal says which rule refused it. Mapping an unknown code to a known
        # status is inventing that answer.
        if not 0 <= reason < len(self._status_of_reason):
            known = ", ".join(_core.DEPLOY_REASONS)  # type: ignore[union-attr]
            raise RuntimeError(
                f"the engine returned deploy reason {reason}, past the "
                f"{len(self._status_of_reason)} reasons it exports ({known}). The compiled "
                f"engine (binary {engine_binary_digest()}, data {build_digest()}) has a "
                "refusal this wrapper cannot name. Add the name to the engine's "
                "DEPLOY_REASONS and the matching member to protocol.DeployStatus; do not "
                "map it to an existing status, which would report a rule that did not fire."
            )
        status = self._status_of_reason[reason]
        if status is None:
            raise RuntimeError(
                f"engine reported {_core.DEPLOY_REASONS[reason]} for a slot command"  # type: ignore[union-attr]
            )
        return status

    def config(self) -> dict[str, object]:
        """Constructor state, JSON-able, for ``ClashParallelEnv.config()``.

        Everything that makes two RustEngines run different battles from the same
        commands: which cards are in the catalogue, the level they run at, and which
        pathfinder and deploy-clamp arms were selected. ``SymmetricRustEngine`` is a
        different engine for this purpose and a checkpoint that does not say so cannot
        be reproduced -- and the clamp has to be named separately from the pathfinder,
        because selecting one does not select the other. The card NAMES do not say
        which card table they were read from, so ``card_table_stamp`` is in here too.
        """
        return {
            "cards": [c.name for c in self._cards],
            "card_level": self.card_level,
            "path_search": self.path_search,
            "ground_y_clamp": self.ground_y_clamp,
            "ground_deploy_point": self.ground_deploy_point,
            # Only when set, so an engine that selects nothing reads as it always did.
            **({"tap_snap": self.tap_snap} if self.tap_snap is not None else {}),
            **(
                {"command_delay_ticks": list(self.command_delay_ticks)}
                if self.command_delay_ticks != (0, 0)
                else {}
            ),
            # Only when there are any, so a plain engine's config reads as it always did.
            **(
                {"calibration_overrides": dict(self.calibration_overrides)}
                if self.calibration_overrides
                else {}
            ),
            # RoyaleGym's own arms (``GYM_ARMS``): a record, never a parameter.
            **({"gym_arms": dict(self.gym_arms)} if self.gym_arms else {}),
            "calibration_digest": calibration_digest(self.calibration),
            # The three things an engine is: the data compiled in, the card table read
            # at construction, and the binary itself. The third was missing, so a
            # rebuild from a changed Rust tree left no trace anywhere.
            "build_digest": build_digest(),
            "engine_binary_sha256": engine_binary_digest(),
            **self._card_table,
        }

    def engine_identity(self) -> dict[str, str]:
        """Which engine this is: the data compiled in (``build_digest``) and the binary
        loaded in THIS process (``engine_binary_sha256``). A trace header records both,
        taken while it records, which is the moment the docstring of
        ``engine_binary_digest`` asks for."""
        return {"build_digest": build_digest(), "engine_binary_sha256": engine_binary_digest()}

    def card_table_stamp(self) -> dict[str, str]:
        """Which card table this engine read, taken when it was constructed.

        ``cards_json_fnv1a64``: FNV-1a 64 of the bytes of the card table the engine runs (the
        one its ``cards.CARD_TABLE`` names, ``card_table_arm``), 16 hex digits, the value
        RoyaleSim's replay fixtures record under the same name.
        ``cards_vintage``: that table's ``provenance.vintage``.
        ``cards_json_hash_source``: ``"engine"`` when the compiled engine reported the
        hash of the table it loaded (``ENGINE_CARD_HASH_NAMES``), and then the vintage
        is "unknown" unless ``cards_json_path`` hashes to the same value;
        ``"disk_at_construction"`` when it was hashed from ``cards_json_path``, the
        file the engine reads, just before and just after the engine read it (a file
        that changed in between is refused); ``"embedded"`` when the engine reads the
        table compiled into it (a wheel built elsewhere, ``embedded_card_table``) and it
        was hashed from that; ``"unavailable"`` when the file could not be found, and
        then the other two are "" and "unknown".
        """
        return dict(self._card_table)

    def _disk_stamp(self) -> tuple[str, str] | None:
        path = self.cards_json_path
        return cards_json_stamp(path) if path is not None and path.is_file() else None

    def _stamp_card_table(self, before: tuple[str, str] | None) -> dict[str, str]:
        engine_hash = _engine_card_hash(self._battle)
        compiled = self.embedded_cards
        disk = embedded_cards_stamp(compiled) if compiled is not None else self._disk_stamp()
        if engine_hash is not None:
            # The table's vintage names the engine's table only if it IS that table.
            vintage = disk[1] if disk is not None and disk[0] == engine_hash else "unknown"
            return _card_table(engine_hash, vintage, "engine")
        if compiled is not None:
            return _card_table(disk[0], disk[1], "embedded")
        if disk != before:
            raise RuntimeError(
                f"{self.cards_json_path} changed while the engine was reading it, so "
                "which card table it holds cannot be said; construct it again"
            )
        if disk is None:
            return _card_table("", "unknown", "unavailable")
        return _card_table(disk[0], disk[1], "disk_at_construction")

    build_digest = staticmethod(build_digest)

    def debug_nudge(self, uid: int, dx: int, dy: int) -> bool:
        """TEST-ONLY: move a live entity by (dx, dy) subtiles."""
        return bool(self._battle.debug_nudge(uid, dx, dy))


#: Own-frame tile centres the symmetry probe deploys on. More than one, and spread
#: across both arena halves and the centre column, because an asymmetry keyed on the
#: ABSOLUTE half is invisible from a tile whose mirror is in the same half, and one
#: keyed on a rounding is invisible wherever the rounding happens to land even. The
#: deploy-point offset measured in September broke 209 of 255 own tiles: a probe that
#: tried a single tile would have had a one-in-six chance of reporting clean.
PROBE_TILES = ((1, 2), (4, 3), (9, 4), (13, 2), (16, 5))

#: Probe verdicts, keyed by engine build, card table and constructor arguments. The probe costs a
#: handful of resets and a tick; a test suite builds hundreds of these.
_PROBE_CACHE: dict[tuple, list[str]] = {}


#: Positional structs and the engine export that names each one's columns.
POSITIONAL_LAYOUTS = (
    ("ENTITY_FIELDS", EntityState),
    ("SPELL_FIELDS", SpellState),
    ("PROJECTILE_FIELDS", ProjectileState),
)


def check_field_order(core: Any) -> dict[str, bool]:
    """Refuse an engine whose positional columns do not line up with this package's.

    WHY THIS EXISTS. EntityState, SpellState and ProjectileState are ``array_like``: the
    engine's state_json sends each row as a JSON ARRAY and it is decoded BY POSITION. A
    type mismatch raises on its own, but two adjacent fields of one type do not -- on
    2026-09-24 the engine gained ``target_uid`` and ``attack_phase``, two ints side by
    side, and a swap between sim's order and this package's would have drawn a uid as an
    attack phase without a word. The day before, DEPLOY_REASONS had failed exactly this
    way: a positional list grew in one repo and not the other.

    THE RULE. The engine's list must be a PREFIX of ours. Ours may be longer -- a newer
    royalegym reading an older engine, whose missing trailing columns decode to their
    "not reported" defaults. The engine's may not be longer, and no shared column may be
    in a different place.

    Returns, per export name, whether that layout was actually checked. An engine that
    exports no field list passes UNCHECKED, and says so, rather than passing silently.
    """
    checked: dict[str, bool] = {}
    for export, struct in POSITIONAL_LAYOUTS:
        theirs = getattr(core, export, None)
        if theirs is None:
            checked[export] = False
            continue
        theirs = [str(f) for f in theirs]
        ours = list(struct.__struct_fields__)
        if len(theirs) > len(ours):
            raise RuntimeError(
                f"the engine sends {len(theirs)} {struct.__name__} columns and this royalegym "
                f"knows {len(ours)}: {theirs[len(ours):]} are new. The engine is newer than "
                "this package; update royalegym before decoding its state."
            )
        for i, (a, b) in enumerate(zip(theirs, ours, strict=False)):
            if a != b:
                raise RuntimeError(
                    f"{struct.__name__} column {i} is {a!r} in the engine and {b!r} here. These "
                    "rows are decoded BY POSITION, so every column from here on would be read "
                    f"into the wrong field without an error.\n  engine: {theirs}\n"
                    f"  here:   {ours}"
                )
        checked[export] = True
    # The extra unit values trail the engine's OWN entity row (``state_json(extra=True)``), so
    # they decode into the right fields only where that row ends here too. An engine whose row
    # grows a column would put every extra one place late. Extras past the ones this package
    # knows are fine: they are the last values of a row, only sent when asked, and the decoder
    # drops them (``check_extra_layouts`` is for a reader that wants them).
    extras = getattr(core, "ENTITY_EXTRA_FIELDS", None)
    base = getattr(core, "ENTITY_FIELDS", None)
    if extras is None or base is None:
        checked["ENTITY_EXTRA_FIELDS"] = False
        return checked
    theirs = [str(f) for f in base] + [str(f) for f in extras]
    ours = list(EntityState.__struct_fields__)
    for i, (name, here) in enumerate(zip(theirs, ours, strict=False)):
        if name != here:
            raise RuntimeError(
                f"the engine's extra unit values would decode column {i}, {name!r}, into "
                f"{here!r} here. They trail the engine's own entity row, so this royalegym "
                f"reads them only after exactly its {len(ours) - len(ENTITY_EXTRA_FIELDS)} "
                f"columns.\n  engine: {theirs}\n  here:   {ours}"
            )
    checked["ENTITY_EXTRA_FIELDS"] = True
    return checked


#: The rows of the engine's whole export (``RustEngine.set_state_extras``): the export that names
#: the columns before them (None for a row of its own), the one that names them, and the type that
#: reads both.
EXTRA_LAYOUTS = (
    ("ENTITY_FIELDS", "ENTITY_EXTRA_FIELDS", EntityExtraState),
    ("PROJECTILE_FIELDS", "PROJECTILE_EXTRA_FIELDS", ProjectileExtraState),
    ("SPELL_FIELDS", "SPELL_EXTRA_FIELDS", SpellExtraState),
    (None, "BUFF_ROW_FIELDS", BuffRow),
    (None, "ARROW_FIELDS", ArrowRow),
    (None, "AREA_FIELDS", AreaRow),
    (None, "ABILITY_WINDOW_FIELDS", ButtonWindow),
)

#: Per coded column of the whole export, the engine's list of names (``state_extra_codes``).
EXTRA_CODE_LISTS = {
    "dash_state": "DASH_STATES",
    "spawner_state": "SPAWNER_STATES",
    "ability_phase": "ABILITY_PHASES",
    "hide_state": "HIDE_STATES",
    "held_state": "HELD_STATES",
    "projectile_kind": "PROJECTILE_KINDS",
    "area_kind": "AREA_KINDS",
    "tiebreak": "TIEBREAK_STATES",
}


def check_extra_layouts(core: Any) -> None:
    """Refuse an engine whose whole export (``state_json(extra=True)``) this package would misread.

    Its rows are arrays decoded by position, as ``check_field_order`` says, so each of our lists
    must be the FIRST columns of the engine's, every one of them: a column the engine lacks would
    read as "not said" on every row, and what asked for it would learn from nothing. Columns it has
    past ours are dropped, so an engine that adds some at the end still runs."""
    needed = [x for base, export, _ in EXTRA_LAYOUTS for x in (base, export) if x is not None]
    missing = [x for x in needed if getattr(core, x, None) is None]
    if missing:
        raise ValueError(
            f"this royalesim does not send the whole export (it has no {', '.join(missing)}; "
            "royalesim 0.1.73 on). Upgrade royalesim, or leave set_state_extras off."
        )
    for base, export, struct in EXTRA_LAYOUTS:
        theirs = [str(f) for x in (base, export) if x is not None for f in getattr(core, x)]
        ours = list(struct.__struct_fields__)
        if theirs[: len(ours)] != ours:
            i = next(
                (i for i, (a, b) in enumerate(zip(theirs, ours, strict=False)) if a != b),
                len(theirs),
            )
            has = repr(theirs[i]) if i < len(theirs) else "nothing"
            raise ValueError(
                f"{struct.__name__} column {i} is {ours[i]!r} here and {has} in the engine's "
                f"{export}. These rows are decoded BY POSITION, so it cannot be read. Use the "
                f"royalesim this royalegym was made for, or newer.\n  engine: {theirs}\n"
                f"  here:   {ours}"
            )


def rotation_probe(engine: RustEngine, tiles: Sequence[tuple[int, int]] = PROBE_TILES) -> list[str]:
    """Deploy each multi-unit card at the same own-frame tile from both seats; report drift.

    THE DIRECT MEASUREMENT of the property a rotation gate assumes. Both seats command
    the same tile in their own frame, so after one tick the two groups must be exact
    rotations of each other. Anything else means some system under the engine is keyed
    on the seat or on the absolute arena frame.

    Multi-unit cards only, because a single unit lands on the tap and a formation is
    laid out AROUND it -- which is where a per-side offset shows up. Troops only:
    a building or a spell does not have a ring.

    This exists because the alternative failed twice. Deciding from a list of which
    keys are asymmetry sources means the list is right only until the engine gains a
    key, and both times it gained one the gates went red pointing at the wrong thing --
    at the observation builder, and at the engine. Measuring the property instead is
    immune to a key nobody has named yet.
    """
    arena = engine.arena()
    tile = arena.subtile
    problems: list[str] = []

    def key(state: BattleState) -> list[tuple[int, ...]]:
        return sorted(
            (e.team, e.kind, e.card_id, e.tower_slot, e.x, e.y, e.deploy_ticks)
            for e in state.entities
        )

    for card in engine.cards():
        if card.count < 2 or card.placement != Placement.TROOP:
            continue
        for tx, ty in tiles:
            if not (0 < tx < arena.tiles_x and 0 < ty < arena.tiles_y // 2):
                continue
            deck = [card.card_id] * HAND_SIZE * 2
            # Start past the opening deploy lockout, or every probe command is refused
            # and the probe reports no asymmetry because it never placed anything --
            # which reads exactly like a symmetric engine.
            engine.reset(
                _PROBE_SEED,
                MatchSetup(
                    decks=[deck, deck],
                    shuffle=0,
                    start_tick=engine.rules().deploy_lockout_ticks,
                ),
            )
            commands = []
            for team in TEAMS:
                ex, ey = to_engine(arena, team, tx * tile, ty * tile)
                commands.append(DeployCommand(team=team, hand_slot=0, x=ex, y=ey))
            engine.step(commands, 1)
            state = engine.state()
            mirrored = mirror_state(arena, state)
            if key(state) != key(mirrored):
                drift = [
                    (a[4] - b[4], a[5] - b[5])
                    for a, b in zip(key(state), key(mirrored), strict=True)
                    if a != b
                ]
                problems.append(
                    f"{card.name} (count {card.count}) at own tile ({tx}, {ty}): "
                    f"offsets (dx, dy) = {sorted(set(drift))}"
                )
                break  # one tile per card is enough to say the vehicle is not symmetric
    return problems


_PROBE_SEED = 7


def _rotation_probe_cached(args: tuple, kwargs: dict) -> list[str]:
    """Probe a THROWAWAY engine built the same way, so the caller's is untouched.

    Probing the instance itself would leave it holding the probe's battle, and a
    constructor that quietly resets what it just built is its own kind of trap.
    """
    # The card table too, the one this engine's cards.CARD_TABLE names: it is read at
    # construction, so it can change with no rebuild.
    overrides = kwargs.get("calibration_overrides") or {}
    cards, compiled = engine_card_table(overrides.get("cards.CARD_TABLE"))
    if compiled is not None:
        table = embedded_cards_stamp(compiled)[0]
    else:
        table = cards_json_stamp(cards)[0] if cards is not None and cards.is_file() else ""
    cache_key = (RustEngine.build_digest(), table, repr(args), repr(sorted(kwargs.items())))
    if cache_key not in _PROBE_CACHE:
        _PROBE_CACHE[cache_key] = rotation_probe(RustEngine(*args, **kwargs))
    return _PROBE_CACHE[cache_key]


def _probe_decks(
    engine: RustEngine, probe_ids: Sequence[int], filler_ids: Sequence[int]
) -> Iterator[tuple[list[int], list[int]]]:
    """The probe battles' hands and decks: ``probe_ids`` in groups of up to HAND_SIZE, each
    group the opening hand of an 8-card deck filled from ``filler_ids`` (then repeated). A
    deck holds at most ONE champion, as a deck in the game does, whatever order the catalogue
    lists them in: the core refuses a side with more champions than ability buttons, and a
    catalogue ordered by a run's card list (``card_names``) can put four in one group, or
    open with them so that every deck's filler holds them. A group holds a champion only as
    its first card, and the filler holds none."""
    champion = {c.card_id for c in engine._cards if c.champion}
    champs = [i for i in probe_ids if i in champion]
    plain = [i for i in probe_ids if i not in champion]
    filler = [i for i in filler_ids if i not in champion]
    while champs or plain:
        group = champs[:1]
        champs = champs[1:]
        take = HAND_SIZE - len(group)
        group += plain[:take]
        plain = plain[take:]
        rest = [i for i in filler if i not in group]
        repeat = [i for i in group if i not in champion] or group
        yield group, (group + rest + repeat * 8)[:8]


_TROOP_RULED_CACHE: dict[tuple, frozenset[str]] = {}


def troop_ruled_spells(engine: RustEngine, battle_args: tuple, overrides: dict) -> frozenset[str]:
    """The names of the catalogue's kind-3 spells (placement ROLLING) that the core judges
    by a TROOP's rule: accepted on free ground in the caster's own half, refused OCCUPIED on
    its own princess tower. Measured on a probe battle built exactly as ``engine``'s, both
    seats, and cached per build, card table, catalogue and constructor arguments. Both seats
    must agree, or the spell is left as it is and the every-card mask gate names it.
    """
    probes = [c for c in engine._cards if c.placement == Placement.ROLLING and card_is_spell(c)]
    if not probes:
        return frozenset()
    key = (
        build_digest(),
        repr(sorted(engine._card_table.items())) if isinstance(engine._card_table, dict)
        else repr(engine._card_table),
        tuple(c.name for c in engine._cards),
        repr(battle_args[2:]),
        repr(sorted(overrides.items())),
    )
    if key in _TROOP_RULED_CACHE:
        return _TROOP_RULED_CACHE[key]
    battle = _core.Battle(*battle_args, **overrides)
    a, t = engine._arena, engine._arena.subtile
    full = 1000 * engine.calibration.int("match.MAX_MANA")
    others = [c.card_id for c in engine._cards if c not in probes]
    verdicts: dict[str, set[tuple[int, int]]] = {c.name: set() for c in probes}
    for group, deck in _probe_decks(engine, [c.card_id for c in probes], others):
        battle.reset(1, [deck, deck], 0, engine._rules.deploy_lockout_ticks, [full, full], None, [])
        state = engine._decode_state.decode(battle.state_json())
        for team in TEAMS:
            tower = a.princess_centers[team][0]
            free = to_engine(a, team, 9 * t + t // 2, 10 * t + t // 2)
            for slot, cid in enumerate(state.players[team].hand):
                if cid not in group:
                    continue
                taps = [engine._wire(DeployCommand(team, slot, x, y)) for x, y in (tower, free)]
                on, off = (engine._status(battle.check_deploy(*tap)) for tap in taps)
                verdicts[engine._cards[cid].name].add((on, off))
    ruled = frozenset(
        name
        for name, seen in verdicts.items()
        if len(seen) == 1 and seen == {(int(DeployStatus.OCCUPIED), int(DeployStatus.OK))}
    )
    _TROOP_RULED_CACHE[key] = ruled
    return ruled


_NO_DEPLOY_REFUSED_CACHE: dict[tuple[Any, ...], bool] = {}


def rolling_spells_refused_no_deploy(
    engine: RustEngine, battle_args: tuple, overrides: dict
) -> bool:
    """Whether the core refuses NO_DEPLOY every ROLLING spell of the catalogue (the Log, the
    Barbarian Barrel, the Royal Delivery) tapped on its own king's block, both seats, although
    the calibration opens that ground to them (placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS =
    client16635_can_place_on_buildings). royalesim 0.1.72 does on a card table older than client
    16.635's. Measured on a probe battle built exactly as ``engine``'s, and cached per build,
    card table, catalogue and constructor arguments. One spell taken there, from either seat,
    and the arm stays open: the mask gates then name any spell that is not.
    """
    probes = [c for c in engine._cards if c.placement == Placement.ROLLING and card_is_spell(c)]
    blocks = engine._arena.king_blocks
    if not probes or len(blocks) != len(TEAMS):
        return False
    key = (
        build_digest(),
        repr(sorted(engine._card_table.items())) if isinstance(engine._card_table, dict)
        else repr(engine._card_table),
        tuple(c.name for c in engine._cards),
        repr(battle_args[2:]),
        repr(sorted(overrides.items())),
    )
    if key in _NO_DEPLOY_REFUSED_CACHE:
        return _NO_DEPLOY_REFUSED_CACHE[key]
    battle = _core.Battle(*battle_args, **overrides)
    full = 1000 * engine.calibration.int("match.MAX_MANA")
    others = [c.card_id for c in engine._cards if c not in probes]
    verdicts: set[int] = set()
    for group, deck in _probe_decks(engine, [c.card_id for c in probes], others):
        battle.reset(1, [deck, deck], 0, engine._rules.deploy_lockout_ticks, [full, full], None, [])
        state = engine._decode_state.decode(battle.state_json())
        for team in TEAMS:
            x0, y0, x1, y1 = blocks[team]
            for slot, cid in enumerate(state.players[team].hand):
                if cid in group:
                    tap = DeployCommand(team, slot, (x0 + x1) // 2, (y0 + y1) // 2)
                    verdicts.add(int(engine._status(battle.check_deploy(*engine._wire(tap)))))
    refused = verdicts == {int(DeployStatus.NO_DEPLOY)}
    _NO_DEPLOY_REFUSED_CACHE[key] = refused
    return refused


_TUNNEL_CACHE: dict[tuple[Any, ...], frozenset[str]] = {}


def _refusing_troop_taps(engine: RustEngine, overrides: dict) -> dict:
    """``overrides`` with placement.ILLEGAL_TROOP_TAP set to refuse, when ``engine`` runs
    another arm (its calibration states the arm it runs, an override of the key being
    followed). Otherwise ``overrides`` itself, so the probe battle is built exactly as the
    engine's; before royalesim 0.1.29 there is no such key and the core refuses."""
    try:
        arm = str(engine.calibration.value("placement.ILLEGAL_TROOP_TAP"))
    except KeyError:
        return overrides
    if arm == "refuse":
        return overrides
    cal = {**overrides.get("calibration_overrides", {}),
           "placement.ILLEGAL_TROOP_TAP": json.dumps("refuse")}
    return {**overrides, "calibration_overrides": cal}


def battle_takes(keyword: str) -> bool:
    """Whether the core's ``Battle`` constructor takes ``keyword``, from its text signature
    (pyo3 ``#[pyo3(signature = ...)]``). False without a core or a signature."""
    sig = getattr(getattr(_core, "Battle", None), "__text_signature__", None) or ""
    return re.search(rf"\b{re.escape(keyword)}\s*=", sig) is not None


def tunnelling_cards(engine: RustEngine, battle_args: tuple, overrides: dict) -> frozenset[str]:
    """The names of the catalogue's troop and building cards (codes 0 and 1) that the core
    accepts in the ENEMY half, on free land well inside the enemy's tower rects, where it
    refuses every other troop and building OUT_OF_TERRITORY: the cards that travel under
    ground (placement.SPAWN_PATHFIND_TERRITORY). Measured on a probe battle built exactly
    as ``engine``'s, both seats, and cached per build, card table, catalogue and
    constructor arguments. Both seats must agree, and the same card must be accepted on
    free land in its own half, or it is left as it is and the every-card gate names it.
    A card the opening deal never puts in hand is not asked, and keeps its code.

    The probe battle REFUSES a troop tapped out of its territory whatever arm ``engine``
    runs (``_refusing_troop_taps``): under placement.ILLEGAL_TROOP_TAP's clamp the core
    accepts every troop tapped in the enemy half, moved back to its own edge, which would
    make every troop a tunneller here. A card's territory does not depend on that arm.
    """
    overrides = _refusing_troop_taps(engine, overrides)
    probes = [
        c
        for c in engine._cards
        if c.placement in (Placement.TROOP, Placement.BUILDING)
        and c.card_kind in ("TROOP", "BUILDING")
    ]
    if not probes:
        return frozenset()
    key = (
        build_digest(),
        repr(sorted(engine._card_table.items())) if isinstance(engine._card_table, dict)
        else repr(engine._card_table),
        tuple(c.name for c in engine._cards),
        repr(battle_args[2:]),
        repr(sorted(overrides.items())),
    )
    if key in _TUNNEL_CACHE:
        return _TUNNEL_CACHE[key]
    battle = _core.Battle(*battle_args, **overrides)
    t = engine._arena.subtile
    full = 1000 * engine.calibration.int("match.MAX_MANA")
    verdicts: dict[str, set[tuple[int, int]]] = {c.name: set() for c in probes}
    ids = [c.card_id for c in probes]
    for group, deck in _probe_decks(engine, ids, ids):
        battle.reset(1, [deck, deck], 0, engine._rules.deploy_lockout_ticks, [full, full], None, [])
        state = engine._decode_state.decode(battle.state_json())
        for team in TEAMS:
            # Own-frame tile (9, 21): the enemy half, mid-lane, clear of every enemy tower's
            # body and inside the rects that close the enemy half to a troop while its
            # towers stand. Own-frame tile (9, 10): free land in the caster's own half.
            enemy = to_engine(engine._arena, team, 9 * t + t // 2, 21 * t + t // 2)
            own = to_engine(engine._arena, team, 9 * t + t // 2, 10 * t + t // 2)
            for slot, cid in enumerate(state.players[team].hand):
                if cid not in group:
                    continue
                taps = [engine._wire(DeployCommand(team, slot, x, y)) for x, y in (enemy, own)]
                far, near = (engine._status(battle.check_deploy(*tap)) for tap in taps)
                verdicts[engine._cards[cid].name].add((far, near))
    ok = int(DeployStatus.OK)
    tunnels = frozenset(name for name, seen in verdicts.items() if seen == {(ok, ok)})
    _TUNNEL_CACHE[key] = tunnels
    return tunnels


#: Ledger keys whose shipped arm is the client's own and deliberately not seat-symmetric,
#: which the core offers no constructor keyword for, and the arms that ARE symmetric, most
#: preferred first. ``SymmetricRustEngine`` selects the first one the ledger lists as a
#: candidate, through ``calibration_overrides``.
SYMMETRIC_ARMS: dict[str, tuple[str, ...]] = {
    # The Arrows ring chain (a royalesim release after 0.1.63): each cast draws its own ring
    # offsets from the battle generator and lays the ring out unmirrored, so a Red volley is not
    # the rotation of a Blue one; the single disc lands each wave on the tap for both seats.
    "spells.WAVE_AREA_MODEL": ("single_disc_one_hit_per_wave",),
    # The client's own lane rule read in the placer's own frame (a candidate since RoyaleSim
    # 1d661b0), else the old rule by the unit's x, which is symmetric but not the client's.
    "targeting.FIRST_TOWER_PICK": ("client_spawn_lane_own_frame", "current_x"),
    # The half-open king block is half-open in the ARENA's frame, so the two seats may tap
    # different own-frame points around their kings; the closed block is the same for both.
    "placement.TROOP_TOWER_TAPS": ("closed_block",),
    # The measured slide lays a death-spawn ring (Golem, Lava Hound) in the arena's frame for
    # both seats, so a Red death is not the rotation of a Blue one; not_read is symmetric.
    "spawner.DEATH_SPAWN_PUSHBACK": ("not_read",),
    # The absolute arm floors an even box's tap in the arena's frame, so a 2x2 building is not
    # the rotation of its twin; the placer's frame is the same for both seats.
    "placement.SNAP_EVEN_CORNER": ("placer_frame",),
    # as_tower_tap moves a tap off an own building by the axis push, measured in arena
    # coordinates; not_relocated moves nothing.
    "placement.TROOP_BUILDING_TAPS": ("not_relocated",),
    # The shipped roll takes a building or crown tower by its square against the box, whose low
    # (min x, min y) edges take a square that only meets them and whose high edges do not, in
    # the ARENA's frame, so a Log that only touches a tower hits it from one side and misses its
    # rotated twin; the closed rectangle against the circle's edge is the same for both seats.
    "spells.ROLLING_HIT_SHAPE": ("rect_vs_circle_edge",),
    # The 16.402 client lays a ground release ring (a spell that drops units) around the landing
    # point moved one native unit as formation.GROUND_DEPLOY_POINT moves a ground summon: absolute
    # x one lower on the arena's left half, absolute y one lower for a side-1 owner (RoyaleSim
    # 0.1.28), so a Red release is not the rotation of a Blue one; "none" is the same for both.
    "spells.RELEASE_GROUND_POINT": ("none",),
    # The tile arm anchors a building's box with its low corner on the tile grid in ARENA
    # coordinates (floor), so a box off the grid moves toward low x and y for both seats; the
    # half-tile arm floors the point the same way. "ignored" centres every box on its point.
    "placement.ENEMY_BUILDING_TAPS": ("ignored",),
    # The 15.535.29 arms break a relocation's tie between equally near fits in the ARENA's
    # order (an interleaved ring for a building, clockwise for a troop); the placer's frame
    # gives the two seats rotated answers.
    "placement.RELOCATION_TIE_ORDER": ("placer_frame_first_found",),
    "placement.TROOP_RELOCATION_TIE_ORDER": ("placer_frame_first_found",),
    # client15535_later_created breaks an equal-distance target tie by creation order, which
    # a mirrored battle's twins do not share; the high own-frame x is the same for both seats.
    "targeting.EQUAL_DISTANCE_TIE": ("own_frame_high_x",),
    # A line card's line (the Royal Hogs): client15535_y_reflection reflects a Red line in y,
    # not by the rotation, and client15535_interleaved_first_ring searches for its centre in the
    # arena's order; the rotation and the corner walk give the two seats rotated lines.
    "formation.LINE_FRAME": ("rotation",),
    "formation.LINE_CENTRE_SEARCH": ("ring_corner_walk",),
    # A formation's explicit offsets (RoyaleSim 0.1.52): the client's arm reads them in a frame
    # that is not the rotation of itself for the two seats; owner_frame_negated reads them in
    # each owner's frame, the same for both. An engine before the key ships nothing to choose.
    "formation.EXPLICIT_OFFSETS_FRAME": ("owner_frame_negated",),
    # The Evo Skeleton Barrel's drop (RoyaleSim 0.1.52): the client's arm puts a Red drop at the
    # table's x as written, not mirrored; owner_frame mirrors it with its owner.
    "spawner.EVO_BARREL_OFFSET_FRAME": ("owner_frame",),
}


def symmetric_overrides(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """The symmetric arm of each ``SYMMETRIC_ARMS`` key this compiled ledger ships some OTHER
    arm of: the most preferred one its ``candidates`` list (the first, if it lists none).

    A key the ledger lacks is left out, so an engine older than the key still constructs;
    one already shipping the arm is left out, so nothing is overridden for nothing; one
    listing none of the symmetric arms is left out, and the rotation probe reports it.
    """
    out: dict[str, Any] = {}
    for key, arms in SYMMETRIC_ARMS.items():
        section, name = key.split(".", 1)
        entry = ledger.get(section, {}).get(name) if isinstance(ledger.get(section), dict) else None
        if not (isinstance(entry, dict) and "value" in entry):
            continue
        listed = entry.get("candidates")
        arm = next((a for a in arms if not isinstance(listed, list) or a in listed), None)
        if arm is not None and entry["value"] != arm:
            out[key] = arm
    return out


class SymmetricRustEngine(RustEngine):
    """``RustEngine`` under the frame-planned pathfinder (``path_search="trace_fitted_astar"``),
    which also selects the fixed-distance knockback, AND the own-frame deploy clamp
    (``ground_y_clamp="deploy_column_range_own_frame"``), which it does not (see
    ``RustEngine.__init__``).

    FOR ROTATION-MIRROR GATES ONLY. The shipped search is the game's own, measured on
    client 16.402, and it is not seat-symmetric: its goal scan and
    neighbour order run in absolute arena coordinates, so a Red unit and its
    rotated Blue twin can publish different equal-cost routes (measured: 20 of 54 twin
    problems on the shipped arena).
    That is the real game and ``RustEngine`` reproduces it. The tests that assert a
    mirrored battle stays a rotation to the end exist to catch seat bias in the ENGINE'S
    OTHER SYSTEMS and in this adapter, so they run under this class, whose routes are
    exact rotations by construction.

    THE DEPLOY CLAMP IS THE SAME KIND OF THING AND HAD TO BE ASKED FOR SEPARATELY.
    ``formation.GROUND_Y_CLAMP``'s shipped arm is measured per side and is deliberately
    not the rotation of itself, so a multi-unit card deployed at mirrored points does
    not land at mirrored positions -- measured through the engine, Skeletons over the
    230 legal mirrored tile centres broke the rotation 22 times under the shipped arm
    and 0 times under the own-frame one. Until the core exposed the key this class set
    only ``path_search``, so the rotation gates ran against the asymmetric clamp and
    correctly reported an asymmetry that is real and intended.

    A KEY WITH NO KEYWORD IS SELECTED THROUGH ``calibration_overrides``: ``SYMMETRIC_ARMS``.
    The first was ``targeting.FIRST_TOWER_PICK`` (RoyaleSim 126992a). Its shipped arm reads
    a summon member's lane in the arena's frame, measured that way on both seats, so a
    Skeleton Army on the centre line splits one member differently for Blue and for Red.
    Three rotation gates went red on it at tick 140 while this class's one-tick probe read
    clean: a lane pick shows only when the members start walking. This class took the old
    ``current_x`` arm until RoyaleSim 1d661b0 added ``client_spawn_lane_own_frame``, the
    client's lane rule read in the placer's own frame, which it now prefers.
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("path_search", "trace_fitted_astar")
        kwargs.setdefault("ground_y_clamp", "deploy_column_range_own_frame")
        kwargs.setdefault("ground_deploy_point", "none")
        # placement.TAP_SNAP's tile-centre arm snaps in the arena's frame; its seat-symmetric
        # arm is "none". By the core's keyword, and only where the core has it.
        if battle_takes("tap_snap"):
            kwargs.setdefault("tap_snap", "none")
        ledger = json.loads(getattr(_core, "EMBEDDED_CALIBRATION_JSON", "{}") or "{}")
        overrides = {**symmetric_overrides(ledger), **(kwargs.get("calibration_overrides") or {})}
        if overrides:
            kwargs["calibration_overrides"] = overrides
        self._probe_args = (args, dict(kwargs))
        super().__init__(*args, **kwargs)

    def symmetry_problems(self) -> list[str]:
        """Where this vehicle is NOT a rotation mirror, measured. Empty means it is.

        Not raised from ``__init__`` on purpose. Some callers want this class for its
        determinism rather than its symmetry -- the spawn-ordinal parity gates, for
        instance -- and refusing to construct would fail six tests whose claim has
        nothing to do with seats. The check belongs where the claim is made:
        ``rotation_divergence`` calls it before measuring anything, and one test
        asserts it is empty so the state of the vehicle is visible on its own.
        """
        args, kwargs = self._probe_args
        return list(_rotation_probe_cached(args, kwargs))

    def symmetry_report(self) -> str:
        """``symmetry_problems`` with what to do about it. Empty when there is nothing."""
        problems = self.symmetry_problems()
        if not problems:
            return ""
        _, kwargs = self._probe_args
        asked = ", ".join(f"{k}={v!r}" for k, v in sorted(kwargs.items()) if v is not None)
        return (
            "SymmetricRustEngine is not symmetric on this engine build. A multi-unit card "
            "deployed at the same OWN-FRAME tile by both seats does not land at mirrored "
            "positions:\n  " + "\n  ".join(problems) + "\n\n"
            "The engine is not wrong. It reproduces a measured property of the real game "
            "that is keyed per side or per arena half, and this class exists to select the "
            f"symmetric arm of every such key. It asks for {asked}, and that is no longer "
            "all of them.\n\n"
            "The arm is chosen at construction. Find the key in "
            "`royalesim.EMBEDDED_CALIBRATION_JSON`, any section: its doc says it is not the "
            "rotation of itself, and one of its candidates is the symmetric arm (often "
            "'none', 'not_read', '*_own_frame' or the pre-measurement arm). Add that key and "
            "arm to rust_engine.SYMMETRIC_ARMS, which selects it through "
            "calibration_overrides. Until then, a rotation gate run on this vehicle measures "
            "a property the real game has and reports it as a defect."
        )
