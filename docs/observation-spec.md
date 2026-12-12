# Observation spec

This page is for contributors writing or reading observation code. It lists every
channel and every vector slot a `royalegym` observation builder writes, the range each
one takes, and whether it is **fair** (something a person watching the match could
write down) or a **reveal**, read out of the half of the state a player cannot see.

The code is `royalegym/obs.py`. This file is the reference. `vector_layout()`,
`vector_offsets()`, `spatial_channels()` and `ObsBuilder.channel_names()` are the same
thing in a form a program can read, and the test suite asserts the two agree.

Throughout, **n** is the number of cards in the engine's catalogue
(`len(engine.cards())`). Everything is in the **acting seat's own frame**: Red's board
is rotated 180°, Red's towers are "own". A mirrored battle gives the other seat a
bit-identical observation, which is why one policy can play both seats.

---

## 1. The fair / reveal split

A builder takes a `Reveal`, a frozen dataclass whose five fields all default to
`False`:

```python
from royalegym import Reveal, SpatialObsBuilder

SpatialObsBuilder()                                   # fair
SpatialObsBuilder(reveal=Reveal(enemy_hand=True))     # cheating, and says so: 4(n+1) more slots
```

**An enabled field adds channels or slots; it is never present-but-zero.** A fair
observation and a cheating one do not have the same width, so a checkpoint cannot
quietly be trained with one and evaluated with the other. Fair fields come first and
keep their indices, so turning a reveal on never moves a fair feature.
`ClashParallelEnv.config()` records the `Reveal` for the checkpoint.

| `Reveal` field | what it opens | cost |
|---|---|---|
| `enemy_elixir` | the opponent's bar, read from the state | **no new slot**: it swaps the source of the slot that already holds the count (§4) |
| `enemy_hand` | the opponent's four hand slots | +4(n+1) vector slots |
| `enemy_next_card` | the opponent's cycle position 5 | +(n+1) vector slots |
| `enemy_deck` | as much of the opponent's deck as the state holds | +n vector slots |
| `enemy_spell_aim` | where the opponent's live spells will land | +1 spatial channel; +2 appended columns on every entity-list `spells` row |

`own_spell_aim` is **not** gated. The player chose where to throw their own spell.

---

## 2. `SpatialObsBuilder`: `spatial`, float32 `[C, 32, 18]`

C = 20 fair, +1 with `Reveal.enemy_spell_aim`. Entities are rasterised into the tile
containing their centre in the own frame. Every plane is clipped to `[0, 64]`
(`SPATIAL_CLIP`).

| # | channel | range | meaning | fair? |
|---|---|---|---|---|
| 0 | `own_ground_troops` | 0..64 | count of own troops on the ground in the tile, a flier a Vines catch holds down included (royalesim 0.1.20 on) | fair |
| 1 | `own_air_troops` | 0..64 | count of own troops in the air | fair |
| 2 | `own_buildings` | 0..64 | count of own **buildings** (crown towers excluded) | fair |
| 3 | `own_towers` | 0..64 | count of own crown towers by centre | fair |
| 4 | `own_hp` | 0..64 | sum of own entity hp / 1000 | fair |
| 5 | `enemy_ground_troops` | 0..64 | as 0, for the opponent | fair |
| 6 | `enemy_air_troops` | 0..64 | as 1 | fair |
| 7 | `enemy_buildings` | 0..64 | as 2 | fair |
| 8 | `enemy_towers` | 0..64 | as 3 | fair |
| 9 | `enemy_hp` | 0..64 | as 4 | fair |
| 10 | `own_deploying` | 0..64 | own entities still inside their deploy timer | fair |
| 11 | `enemy_deploying` | 0..64 | as 10 | fair |
| 12 | `water` | 0..1 | fraction of the tile's four half-cells that are water (static) | fair |
| 13 | `no_deploy` | 0..1 | fraction flagged no-deploy (static) | fair |
| 14 | `enemy_troop_zone` | 0 or 1 | where the OPPONENT could put a troop right now | fair |
| 15 | `own_spells` | 0..64 | own live spell objects by current centre | fair |
| 16 | `enemy_spells` | 0..64 | the opponent's live spell objects by current centre | fair |
| 17 | `own_spell_aim` | 0..64 | own live spells by aim point (landing point; a Log's roll end) | fair |
| 18 | `own_stunned` | 0..64 | own entities with `stun_ticks > 0` | fair |
| 19 | `enemy_stunned` | 0..64 | as 18 | fair |
| 20 | `enemy_spell_aim` | 0..64 | the opponent's live spells by aim point | **reveal** |

One known gap in the "fair" column: a unit invisible to its enemy, such as a Royal Ghost, is
still shown to the enemy seat. It is counted in `enemy_ground_troops` (5) and `enemy_hp` (9)
where it stands, and the entity-list builder writes it a full row. The status planes
(`unit_status`) and the entity rows' `unit_status` columns mark it invisible; neither hides it.
Hiding it waits on a measurement of what a player sees in the real game. It is not fixed.

Channels 0–11 are integer sums converted to float32 exactly once, so no plane can
depend on the engine's entity list order (see `obs.py`, NO FLOAT MAY DEPEND ON ENTITY
LIST ORDER).

`ObsBuilder.spatial_layout()` returns `(name, is_static)` per plane. **Static** means a
function of the arena alone (`water` and `no_deploy`, and nothing else), so a consumer
that stores observations can hold those two once instead of once per transition. Read
the declaration rather than deciding by sampling. `own_towers` and `enemy_towers` are
constant on any sample in which no tower falls, because a crown tower never moves. A
consumer that concluded "static" from that would never see a tower destroyed. A test
asserts exactly that.

### Unit velocity (`unit_velocity`, off by default)

`SpatialObsBuilder(unit_velocity=True)` appends eight planes after every other optional block
(and before the reveal planes): how far each unit moved since this seat's last observation.
`own_dx_plus`, `enemy_dx_plus`, `own_dx_minus`, `enemy_dx_minus`, then the
same four for dy.

* **Units.** Tiles per 5 ticks (250 ms), in the seat's own frame: the displacement in subtiles,
  times 5 over the real tick gap since the seat's last observation, so a Knight reads 0.300 at
  both 250 and 500 ms decisions. Each axis is clipped to 3 tiles (an underground Miner reaches
  3.25), rounded to whole thousandths half away from zero, so both seats round alike.
* **Sign.** A plane holds no negative value, so each axis splits into `_plus` and `_minus`.
  +y is toward the enemy king for both seats; Red's view of the mirrored battle is Blue's.
* **Merge.** The magnitudes of the units on a tile add up: two units moving apart both show.
* **Who counts.** Every unit and building the seat saw at its last observation, by uid; a new
  uid (a deploy, a spawn) has no motion yet, and crown towers are in none of the planes. Spells
  and projectiles carry no uid and get none: their aim points are planes already.

Every value is whole thousandths, so it is stored exactly. A learner that stores planes as bytes
must keep these eight as floats (RoyaleLearn: `rollout.codec_float16_planes`).

### What is deliberately not here

* `own_troop_zone` and `own_building_zone` were deleted. The action space is
  `Discrete(2305)` = no-op + 4 hand slots × 18 × 32 tiles, so the **mask already
  states per-slot, per-tile legality exactly**. The zones were a coarser restatement
  of it. They cost two of the three `PlacementOracle.point_grid` calls the
  observation made per seat per step. Measured: 6.66 → 2.66 `point_grid` calls per
  `env.step` (both seats). The measurement alternated the two trees three times in one session, because the absolute numbers move by a third with machine load while the comparison does not. The suite's own throughput report went 766 -> 953 `env.step`/s on the Rust engine and 475 -> 580 on `MockEngine` (medians of three rounds).
* `enemy_troop_zone` stays. It is about the opponent's options and is in no mask.
* A knockback channel. Under `knockback.DURATION_MS = 0` the push is instant and the
  timer reads 0 between ticks, so the plane would be a constant zero no coverage
  guard could check. `knockback_ticks` survives as a per-entity feature.

### An open question: stun is nearly invisible at 500 ms decisions

A Zap's stun is 10 ticks and a decision is 10 ticks. Measured on the Rust engine: a
Zap cast at tick k of a decision leaves `stun_ticks` = k at the **one** observation
that follows (1, 4, 6, 10 for k = 0, 3, 5, 9) and 0 at every observation after. So
`own_stunned` / `enemy_stunned` fire for at most one step per Zap, and the entity
row's `stun_ticks / 100` reads 0.01 to 0.10 for that one step. At `decision_ms` 250 (5
ticks a decision) the same stun shows on one or two observations.

The features stay as "is stunned **now**". That is what the engine reports, and it is
what the seat-flip and cell-by-cell tests can check exactly. "Was stunned since the
last observation" is the feature a policy could actually use, but it is a different
thing: it depends on the decision rate and not only on the state. Recorded here rather
than changed quietly.

## 3. `mask_planes`, int8 `[4, 32, 18]`, both builders

The flat `action_mask` with index 0 (the no-op) removed, reshaped. The action space
is laid out as `1 + slot * ny * nx + y * nx + x`, so this is a **view**, not a
recomputation: `mask_planes[slot, y, x] == action_mask[encode(slot, x, y)]`.

`action_mask`, int8 `[2305]`, is still there for the policy head. The info dict no
longer repeats it. `ClashParallelEnv.state()` leaves out both. Legality is not
state, and a centralised critic does not need 2 304 duplicated numbers per seat.

A parser whose action space is not a grid returns `None` from `mask_plane_shape()` and
the key is simply absent.

---

## 3b. `card_ids`, uint8 `[2, 32, 18]`, `SpatialObsBuilder` only (behind a flag, default off)

AGREED WITH learn BEFORE IT IS WIRED, because their stem does an embedding lookup on these
and most of the ways to get it wrong fail silently rather than loudly.

`spatial` cannot tell a Giant from a Knight standing on the same tile: it carries no
per-unit card identity. That is a ceiling on play quality and it is invisible in any
throughput comparison, which is why D2 was nearly decided on the wrong axis. These planes
close it without a new trunk.

| | |
|---|---|
| key | `card_ids`, its OWN key, not a slice of `spatial` |
| shape | `[2, 32, 18]` — plane 0 own, plane 1 enemy, in the seat's own frame |
| dtype | `uint8`, declared `Box(0, vocab - 1, dtype=np.uint8)` |
| vocab | `num_cards + 2`, from the LOADED card table: one index per card, plus empty ground and crown towers |
| switch | `SpatialObsBuilder(card_identity=True)`, shipped 2026-09-24; OFF by default |

**Why its own key and not a channel of `spatial`.** `spatial` is declared
`Box(0.0, SPATIAL_CLIP, float32)`, and a learner's codec picks exact-versus-scaled-half
storage from the declared bounds. A card id inside a float box is stored as a scaled half,
comes back as 6.997 instead of 7, and `.long()` reads card 6. Nothing fails; the policy
learns from a catalogue that is subtly wrong. `mask_planes` is already a separate
integer-valued key, so this follows a path the codec has met.

**The vocabulary.**

| index | meaning |
|---|---|
| 0 | empty tile |
| 1 | a crown tower, which is not a card |
| 2 + `card_id` | a unit of that card |

Index 0 is reserved so that "nothing here" and "the first card in the catalogue" are not
the same number. Crown towers get index 1 for exactly the same reason one step along: they
are the only entity class carrying no card (`card_id == EMPTY_CARD == -1`), and leaving
their tiles at 0 would make 0 mean both "empty ground" and "a tower stands here". It also
carries real information rather than a constant, because a destroyed tower's tile becomes
genuinely empty. Units a spell releases are NOT in this class; the engine reports them
under the releasing spell's catalogue id, so they are ordinary cards.

**The vocabulary size is not a constant.** It is a fact about the table the engine loaded.
This paragraph said "100 cards on the 15.535 table" until 2026-09-24, when the engine loaded
101 -- the census moves as cards become loadable, which is the paragraph's own point made at
its own expense. It is published as the `card_ids` Box's upper bound, so a network sizes
`nn.Embedding(observation_space["card_ids"].high.max() + 1, C)` at construction. That also
puts it in RoyaleLearn's `EnvSpec` with no separate channel: `rollout/envspec.py` records
every observation key's shape, dtype, low and high from the observation space itself. A
literal would be wrong on the next census, and an embedding sized by guessing truncates
silently.

**Catalogue ids are POSITIONAL, and that is the trap this ships with a guard against.**
Making one more card loadable renumbers every later id, so an embedding table indexed by
those ids would have the same checkpoint reading a different game afterwards with nothing
failing. So the planes ship with an explicit `card_names` list recorded in the run
identity: a renumber is then a REFUSAL rather than a quiet reinterpretation. If the
vocabulary ever exceeds 255, construction refuses and names the storage decision instead of
widening the dtype silently.

**Ties are broken by lowest `uid`, and this is not cosmetic.** `BattleState.entities` is
NOT in uid order — a live battle gives `[0, 2, 4, 1, 3, 5]` — so "whichever comes first"
would make the plane a function of iteration order, and two runs of one seed could differ.
`uid` is unique for a whole battle and never reused.

**Spells in flight do not appear here**, and that is structural rather than a choice:
`BattleState.spells` is a separate list from `entities`, so a live spell has no entity and
no tile. This matches the same object being invisible to a learner's committed-elixir
accounting, which is the one outcome that creates no new discrepancy between the two.

**Default OFF.** Turning it on changes what a network sees, so a network trained without
it cannot read the new shape. With the switch off the observation is byte-for-byte the
shipped one -- no new key, the same vector width and offsets, the same `config()`.

**What the switch turns on, as shipped.** One switch, because it is one change to what a
network sees:
- `card_ids` as above (`obs.card_id_planes`).
- `enemy_last_card` in the vector, one-hot `[n+1]`, the last card the enemy played (D2's
  decision put it with the planes). It sits at the END of the fair block, so no existing fair
  offset moves, and it is read from the same cycle memory `enemy_possible_hand` uses.
- `config()` records `card_identity: true` and `card_names`, the catalogue in order; a builder
  constructed with `card_names` REFUSES to bind to an engine whose names differ, naming the
  first id that moved.

The memory learns a play by diffing two hand snapshots, one per decision. That is exact
because a seat plays at most one card per decision; a caller that steps twice without
observing in between can let the second card -- the one that replaced the first -- enter and
leave inside one gap, where no diff can see it. The env never does that; a hand-written
harness can.

**These planes enter at the STEM, and the trunk is unchanged** (learn). `card_ids` is a
separate key, embedded and concatenated into the channels, so adding it widens one
convolution and adds one embedding table whose input width is a constructor argument. That
is the fact that makes landing them after the Rust port cheap rather than a rework, and it
is why the port targets today's shape: the equality harness holds both implementations to
each other, so a new plane is a change both sides make and the harness catches the
divergence.

**FLIPPING THE FLAG IS A TWO-REPO CHANGE, NOT A CONFIG EDIT** (learn). A new observation
KEY is the right storage decision and it is not free on the learner's side, where a new
float channel inside `spatial` would have cost nothing. It touches four things there: the
codec learns a third key, since it reads `spatial` and `vector` and derives `mask_planes`
from the mask and has no general any-key path; the buffer's row layout and `row_bytes`
change, and that is the number the shared-memory rectangle is sized from; `ObsBatch` gains
a field, and so does every site that constructs one; and the stem does the lookup and
concatenates. So the flag is off by default on BOTH sides, and turning it on is a
coordinated change rather than a switch. The cost is worth paying: the alternative was a
card id stored as a scaled half, which fails silently, and silent is worse than work.

### `unit_ids`, uint8 `[2, 32, 18]` (behind its own flag, default off)

`card_ids` names the card that PRODUCED each unit. A summon carries its producer's card, so
the Witch's skeletons read "Witch", Tombstone's read "Tombstone", and one kind of unit sits
under every card that makes it. `SpatialObsBuilder(unit_identity=True)` adds `unit_ids`: the
unit's OWN type on each tile, own plane then enemy plane, as `card_ids` lays them out.

| | |
|---|---|
| key | `unit_ids`, its own key beside `card_ids` (it does not need it) |
| values | 0 = empty; `1 + u` for unit type `u`, its place in the vocabulary |
| vocabulary | every unit name the loaded card table can put on the board, crown towers included, sorted by name (royalesim 0.1.17 on) |
| ties | the lowest uid, as in `card_ids`, so both keys describe the same unit on each tile |
| pinning | `config()` records `unit_names`. A builder given `unit_names` numbers units by their place in it, by name: the pin may hold more names than the engine says, in any order, and an engine type the pin lacks is refused |
| refused | an engine that says no vocabulary (MockEngine), and a unit whose type is not said (-1) |
| aliases | `unit_aliases=` writes a row as its base type when the two are one unit to a player (`obs.SAME_UNIT_ALIASES`: eleven rows, e.g. the Graveyard's skeleton as Skeleton, the Goblins card's goblin as Goblin); the aliased names leave the vocabulary, and `config()` records the map |

**One vocabulary across card tables.** A newer card table, or a newer royalesim on the
same table, can insert unit types, which shifts the engine's index of every later one. Pin
the names of every table you train on (`SpatialObsBuilder(unit_names=...)`, appending as
tables add types) and each unit keeps one id and the observation one `unit_ids_digest`
whichever table a battle loads. A pin equal to the engine's list numbers units exactly as
no pin does. `unit_aliases` may then name a type only one of the tables has.

Like `card_ids`, the key holds category ids, not amounts: a network embeds it rather than
scaling it. A trace header carries the vocabulary as `unit_types`, and every frame's entity
rows carry `unit_type`, so a viewer can name each unit by type.

**What an alias drops.** Three of the shipped aliases differ from their base in one timing a
player cannot read off the unit (`obs.SAME_UNIT_ALIAS_DIFFERENCES`): the Goblins card's
goblins stab first 200 ms later than the Goblin Barrel's, the Goblin Hut's waves deploy in
500 ms instead of 1000, and the second of the Three Musketeers fires its first shot one tick
later. For the goblins, `card_ids` still names the producer, so the difference is recoverable
when `card_identity=True` is on too. `unit_aliases` does not require it. A pair the engine
plays differently stays apart. The evolved Goblin Cage's brawler joined once royalesim 0.1.20
played it at the plain brawler's hp; its evolved status bit still says it is the evolved one.

### `spell_ids`, uint8 `[4, 32, 18]` (behind its own flag, default off)

`SpatialObsBuilder(spell_identity=True)` (it needs `card_identity=True`) adds `spell_ids`:
which card made each live spell object, in the `card_ids` vocabulary (`2 + card_id`, 0 =
nothing). The planes are `own_at` and `enemy_at`, each object at its current centre, then
`own_aim` and `enemy_aim_seen`, each object at its aim: the landing point, the roll's end, or
the centre for an object that acts where it sits. The enemy's aim shows only once a player
could read it (the rule of `enemy_spell_aim_seen`). Two objects on one tile of one plane keep
the lower id.

**Not only spell cards.** The engine's `spells` list holds every live spell OBJECT, under the
base card id of whatever made it. That is cast spells, and also the effects troops and
buildings leave behind:
- evolution effects: the Evo Firecracker's fireworks, the Evo Cannon's barrage, the Evo Elite
  Barbarians' spear Rage, the Evo Princess's freeze areas;
- death bombs and areas (Balloon, Giant Skeleton, Bomb Tower) and deploy blows (Mega Knight);
- hero abilities, and a Skeleton Barrel's drop.

A player sees each of these on the board. A troop's or building's id here means an effect it
left; `CardInfo.card_kind` says which kind of card it is. An object the engine creates at its
landing point (the Evo Cannon's bombs) shows that tile from its first tick, because its centre
is its aim; the bombs' offsets from the cannon are fixed, so a player who knows the card knows
them too.

**Spell cards apart from effects (`effect_identity=True`, off by default, needs
`spell_identity`).** A player tells a Fireball from an Evo Cannon's bombs or a death bomb. With
the flag, `spell_ids` has 8 planes: the first four hold only objects of spell cards, and four
more, `own_effect_at`, `enemy_effect_at`, `own_effect_aim`, `enemy_effect_aim_seen`
(`obs.EFFECT_ID_PLANES`), hold the objects of every other card, under the same rules. The
catalogue decides which is which (`CardInfo.card_kind`): a Heal is a spell card, so it stays.
Folded back together by the lower-id rule, the 8 planes are the 4 without the flag.


## 3c. Queued: positional channels (NOT built)

Recorded so the reasoning survives, including the part of it that was WRONG, because the
wrong version is the one a reader is likely to re-derive.

**The dead claim.** Counting distinct per-tile feature vectors in `spatial` gives 11 to 18
distinct vectors across 576 tiles, with the most common covering 43% of the board. Measured
on build `d872d792711934c2`, blue seat, at steps 0, 20 and 60 of a played battle with 6, 12
and 15 entities on the board; the 43% held at all three. It is
tempting to conclude that a pointer head, which scores a tile by an inner product with that
tile's features, therefore has ~18 logits available and cannot separate 250 tiles by any
weights. **That conclusion is false.** The head's inner product is not with this array: the
learner's trunk concatenates two coordinate planes, normalised y and x, into the stem's
input, so the feature map the head sees distinguishes two empty tiles by construction. The
measurement is real and the inference on top of it is not.

**What is true**, in learn's formulation: what distinguishes two empty tiles is their
coordinates plus whatever falls inside the receptive field, which at four residual blocks of
3x3 convolutions is roughly 9 to 11 tiles. So a tile further than that from every entity is
described by its position and the static planes alone. That predicts a policy can learn
"deploy at this coordinate" and cannot learn "deploy 14 tiles from that Giant" without more
depth. It is weaker than the dead claim and, unlike it, checkable.

**The queued channels.** Distance to each tower, and lane. Worth a plane each because a 3x3
convolution stack has to spend DEPTH computing something an input plane could simply state,
and depth is what this network does not have much of.

**Not built yet.** They would land as another opt-in, after the card-identity planes, so
no existing layout changes.

**These do NOT overlap with `card_ids`.** The card planes differentiate about 19 OCCUPIED
tiles of 576; the tiles a positional channel helps are the empty ones. Two different gaps,
and easy to count as one.


## 4. The flat `vector`, float32 `[12n + 43]` (fair)

All slots are clipped to `[0, 1]`. The offsets in the table are for n = 16, which is
`MockEngine`'s default catalogue and what the test suite runs on. It is **not** the
full card list, which is larger and gives a wider vector. Read offsets from
`vector_offsets(n, reveal)`. Never copy a number out of this table into code.

| slots (n=16) | field | size | range | meaning | fair? |
|---|---|---|---|---|---|
| 0 | `own_elixir` | 1 | 0..1 | own elixir / MAX_MANA | fair |
| 1 | `enemy_elixir` | 1 | 0..1 | opponent's elixir / MAX_MANA (**counted**, see below) | fair (source switches under `Reveal.enemy_elixir`) |
| 2–69 | `own_hand_cards` | 4(n+1) | 0/1 | hand slot card one-hot; index n = empty slot | fair |
| 70–73 | `own_hand_cost` | 4 | 0..1 | hand slot elixir cost / MAX_MANA | fair |
| 74–77 | `own_hand_affordable` | 4 | 0/1 | affordable right now: the bar less `own_pending_cost` pays it, and it has no play waiting | fair |
| 78–81 | `own_hand_pending` | 4 | 0/1 | this slot's card has a play waiting to run (command delay, RoyaleSim df69520); the seat's own taps only. Always 0 under `match.DELAYED_PLAY_HAND = client16635_cycles_at_touch` (royalesim 0.1.60), where the card leaves the hand at its touch | fair |
| 82 | `own_pending_cost` | 1 | 0..1 | elixir the own waiting commands hold / MAX_MANA | fair |
| 83–99 | `own_next_card` | n+1 | 0/1 | cycle position 5 | fair |
| 100–150 | `own_cycle_6_8` | 3(n+1) | 0/1 | cycle positions 6, 7, 8; index n = not deduced yet | fair |
| 151–166 | `own_deck` | n | 0/1 | own deck multi-hot, as deduced so far | fair |
| 167–183 | `own_last_card` | n+1 | 0/1 | last card own played; index n = none yet | fair |
| 184 | `own_ticks_since_play` | 1 | 0..1 | ticks since own last play / 600, clipped | fair |
| 185 | `own_elixir_leaked` | 1 | 0..1 | own elixir lost to the cap so far / 20, clipped | fair |
| 186–201 | `enemy_cards_seen` | n | 0/1 | cards the opponent has played at least once | fair |
| 202–217 | `enemy_possible_hand` | n | 0/1 | cards that could be in the opponent's hand now | fair |
| 218 | `enemy_plays` | 1 | 0..1 | opponent's plays this match / 40, clipped | fair |
| 219–221 | `own_tower_hp` | 3 | 0..1 | tower hp / max, `[king, left, right]` | fair |
| 222–224 | `enemy_tower_hp` | 3 | 0..1 | the same, in the opponent's own-frame slots | fair |
| 225–226 | `crowns` | 2 | 0..1 | own crowns / 3, enemy crowns / 3 | fair |
| 227–228 | `king_active` | 2 | 0/1 | own king active, enemy king active | fair |
| 229–231 | `clock` | 3 | 0..1 | regulation left / regulation, in overtime, overtime left / overtime | fair |
| 232–234 | `elixir_rate` | 3 | 0/1 | one-hot over 1x, 2x, 3x (triple elixir late in overtime, RoyaleSim df69520 on) | fair |
| appended | `enemy_hand_cards` | 4(n+1) | 0/1 | the opponent's hand | **reveal** (`enemy_hand`) |
| appended | `enemy_next_card` | n+1 | 0/1 | the opponent's cycle position 5 | **reveal** (`enemy_next_card`) |
| appended | `enemy_deck` | n | 0/1 | the opponent's deck | **reveal** (`enemy_deck`) |

600, 20 and 40 are presentation constants (`PLAY_GAP_TICKS`, `LEAK_SCALE`,
`PLAYS_SCALE`) that decide where a feature saturates. They are not game numbers and
are not read from calibration.

### 12n + 43, not 12n + 36

The specification this rewrite was built to called the width 12n + 36. It is 12n + 43,
and the extra slots are real rather than accidents. The arithmetic, term by term:

| block | width |
|---|---|
| the previous layout | 5n + 30 |
| `own_deck` | + n |
| `own_cycle_6_8` | + 3n + 3 |
| `own_last_card` | + n + 1 |
| `enemy_cards_seen` | + n |
| `enemy_possible_hand` | + n |
| `own_ticks_since_play`, `own_elixir_leaked`, `enemy_plays` | + 3 |
| `elixir_rate`'s 3x slot (RoyaleSim df69520's triple elixir) | + 1 |
| `own_hand_pending`, `own_pending_cost` (RoyaleSim df69520's command delay) | + 5 |
| **total** | **12n + 43** |

The previous layout's 5n + 30 includes the one enemy-elixir slot, which is kept and
now holds the count, so it is not double-counted. A test asserts 12n + 43 directly.

### The counted enemy elixir

`enemy_elixir` is maintained by the builder, not read from the state, and this is the
one fair feature that needs saying carefully.

* It is **seeded once**, at the start of the match, from the opponent's bar. The
  starting amount is public, and a curriculum start that hands one side extra elixir
  is equally public. After that the state's copy is never read again.
* From there it is the engine's own arithmetic (`protocol.ElixirLaw`, derived from
  `calibration.json` and `globals.csv`): pay for each play seen, regenerate over the
  ticks that passed at the rate the clock says, clamp at the cap. All in integer
  "fine" units (one elixir is `lcm(regen 1x, regen 2x)` of them), because
  milli-elixir cannot carry the law. A tick is worth 17.857… milli at the shipped
  numbers, and a milli-space sum drifts inside one match.
* A **play** is a public event: a unit appears, a spell is cast. The builder reads it
  from the opponent's hand changing between two observed states, which names the same
  event and names the card exactly.

The result is bit-exact against the bar the engine keeps, in every battle without a card
that pays elixir (below), which is why it belongs in the fair set rather than being an
estimate. `Reveal.enemy_elixir` swaps in the value
read from the state. A test plays a battle out and asserts the two agree at every
step, from both seats, on a busy game and on a quiet one (the quiet game is what
exercises the cap). Verified exact, per step, on: the opening, a `start_tick` that
crosses the 2x threshold, a start already in overtime, asymmetric starting elixir,
`decision_ms` of 50 (one tick per step) and 3000 (sixty), a randomised mid-game
curriculum, and a game quiet enough to sit at the cap.

**`MatchMemory.exact`** says when it cannot be. The same law runs on the player's own
bar, which is visible, so the count is checked every step against a number the memory
is not allowed to guess at. The moment the two disagree, `exact` goes False and stays
False for the match. Three things make that happen: a deck that repeats a card (a play
that swaps a card for itself changes no hand slot, so it is unseen; a real deck is
eight distinct cards), an engine whose elixir law is not the one in
`calibration.json`, and a unit that pays elixir. The Elixir Golem pays its OPPONENT one
elixir when it dies and half of one for each golemite and blob; the Elixir Collector
pumps elixir for its owner and pays it when it dies. A player can count those (the rules
are public and the deaths are on the board), and `SpatialObsBuilder(elixir_income=True)`
does: each producer is followed from the states as the engine runs it (its timer starts when
its deploy ends, a stun holds it, a payout due at the cap waits for the first tick below it,
and from royalesim 0.1.69 a Rage speeds it and a slow or a Freeze slows or holds it, by each
buff's SpawnSpeedMultiplier, `RustEngine.buff_spawn_speeds`), and each death is paid when the
unit is gone (`MatchMemory.count_income`; it needs an engine that says what each unit pays,
`RustEngine.unit_mana`, royalesim 0.1.43 on). A buff whose column the card table does not give
turns `exact` False. What lands between two observations is dated only so far. A buff is dated
from its ms left and the time the card table hangs it for (`RustEngine.buff_times`) where just
one such time puts its landing inside the interval and every record giving it hangs it once: an
Ice Wizard's shot (2500 ms) and a Snowball (3000) are dated exactly at any cadence up to 10
ticks on the 15.535, 16.635 and 17.456 tables. Anything else is taken to land just after the
earlier observation: a stun, a Rage (its area hangs it again every 300 ms, so the ms left dates
only the last hit), a buff that two times fit. That is exact for every tick observed and for a
Zap or a Freeze cast at an observation, and at the env's 10 for a Rage spell cast at an
observation, but anything landing later in the interval is dated early. Of two of one buff in
one interval only the later shows, and it is dated alone, so the earlier acts late. A stun or a
buff that lands and runs out between two observations (a Zap's 10-tick stun under a longer
cadence) is not seen at all. A Collector whose deploy ends between two observations (20 ticks or more apart) is
started at the later one, and a death is paid at the observation that shows it. Each can move a
payout off the engine's tick, and then `exact` goes False. Off, which is the default, the count
takes in none of it. That gap is held by
`tests/test_enemy_queue.py::test_the_memory_counts_an_elixir_golem_death` (a strict xfail
while the default does not count it). The builder then resyncs the own bar from the observed value so it
stops drifting. It leaves the enemy count alone, because the only way to repair it
would be to read it. A training run that wants the guarantee can assert `exact`.

### The cycle features

A card played goes to the back of an 8-card cycle. Hand is positions 1–4,
`next_card` is 5, and 6–8 are behind it.

* `own_cycle_6_8` starts unknown (all three one-hots point at index n) and learns one
  position per play, so the whole cycle is visible after three plays. `own_deck` fills
  in the same way.
* `enemy_possible_hand` is the same rule applied to the opponent: the last four cards
  they played are exactly the four behind their hand, so those are 0 and everything
  else is 1. "Everything else" is the whole catalogue until eight distinct cards have
  been seen, at which point their deck is known and the answer narrows to it.

### Ability buttons by index (`button_index`, off by default)

The action space presses button k, and the mask's tail says whether button k is ready, but the
card-status button fields are keyed by card. Which card button k is follows the deck order: two
heroes dealt in the other order swap buttons. `SpatialObsBuilder(button_index=True)` appends,
for K = the parser's buttons:

* `own_button_cards`: button k's card, one-hot [K x (n+1)] like `own_hand_cards`; n = no button.
* `own_button_available_by_index`, `own_button_spent_by_index`,
  `own_button_cooldown_by_index` [K]: the same status as the card-keyed fields, per index.

They come after the card-status fields and before any reveal field, so with the switch off no
offset moves. Read them through `vector_offsets()` by name.

### The enemy's cycle order (`enemy_queue`, off by default)

A played card goes to the back of its side's 8-card cycle, so the cards behind the enemy's hand
are its last plays, oldest first. After four plays, a player who watched them knows the enemy's
next card (the fourth most recent play) and the three after it. `enemy_possible_hand` rules
those four out of the hand as a set; `SpatialObsBuilder(enemy_queue=True)` appends their order:

* `enemy_queue_5_8`: the enemy's cycle positions 5, 6, 7 and 8, one-hot [4 x (n+1)], position
  5 (its next card) first. Index n means not deduced: no play has reached that position yet.

While played slots wait for their refill (one slot per refill period, a rule of the clock), that
many more cards are behind the hand, and the queue reaches that much further back. Under a
command delay that is not counted: a delayed play's card can leave the enemy hand at a touch the
client does not show (royalesim 0.1.60's `match.DELAYED_PLAY_HAND`), so the memory takes each play
from its run and does not read the enemy hand. Nothing is
deduced once the elixir count is not exact (`MatchMemory.exact`), since a missed play would shift
every position. Only the enemy's plays are logged; the own cycle has its own fields.

### Own commands and the enemy's cycle (three options, each off by default)

Both builders take them; each appends after `enemy_queue_5_8`.

* `own_button_pending=True`: `own_button_pending` [K], 1 where own ability button k has a press
  waiting to run (under a command delay). K is the parser's button count, and a parser without
  buttons is refused.
* `own_waiting_plays=True`: `own_waiting_plays` [2 x 5], the own plays waiting to run, soonest
  first: present, the tap's own-frame x / width and y / height, ticks left / 32, cost / MAX_MANA.
* `enemy_card_cycle=True`: `enemy_card_cycle` [2 x n]. First, per card, the plays until it is back
  in the enemy's hand, / 4, from the deduced cycle `enemy_queue_5_8` shows (position 5 is 1 play
  away). It is 0 for a card in hand, or where the queue is not deduced. Then, per card, (plays
  since the enemy last played it + 1) / 8, so a card just played reads 1/8. A card played before
  the last 8 plays reads 1, and one never played reads 0.

All three are what a player knows: its own commands, and the enemy's plays it watched.
`EntityListObsBuilder` also takes the vector options `SpatialObsBuilder` always had
(`evolutions`, `evolution_progress`, `card_status`, `button_index`, `enemy_queue`,
`elixir_income`), and writes the same vector for the same options.

### The builder is stateful

These features make the builder carry a `MatchMemory` per seat. Two guards keep one
episode out of the next. `ObsBuilder.reset(state)`, which the env calls, re-seeds both
seats. And `MatchMemory.observe` re-seeds whenever the clock moves **backwards**,
which can only be a new battle. `observe` is also idempotent by tick, so building the
same state twice cannot drift. That is what lets the seat-flip and list-order gates
build the same state dozens of times.

Tests replay a seeded episode twice in the same env and require the two observation
sequences to be identical, with a plant that removes both guards and shows the
difference.

`unit_velocity` adds one more memory per seat, a `UnitTrack`: where the seat saw each unit at
its last two observations. It keeps the same guards (cleared by `reset`, forgotten when the tick
goes back, unchanged by a rebuild of the same tick) and is saved with a snapshot; a builder with
`unit_velocity` refuses a snapshot saved without it. It is per seat because the env builds both
seats from one builder on every state.

### A seat that reads only legality (`mask_only`)

`env.reset(options={"mask_only": ["red"]})` skips building the named seats' observations
for that episode. Each such seat gets `ObsBuilder.mask_only(mask)`: every key `build`
returns, at the same shape and dtype, all zero except the mask entries (`action_mask`,
`mask_planes`, `ability_ready`), which are exactly what a build writes. It is for a seat
played by something that reads nothing else: the scripted opponents of
`opponents.ladder()` read `mask_planes` and choose the same move from either observation.
A policy, a clone or a frozen snapshot needs the full observation.

* The other seat's observation is byte for byte what it is when both are built.
* A skipped seat's `MatchMemory` does not move, so the option holds for the whole episode
  and the next `reset` builds every seat again. `snapshot()` is refused in such an episode
  (the skipped memory was never kept), and so is `state()` when Blue is skipped.
* It saves about one build per step: with every observation option on, a step runs about a
  fifth faster.
* A seat found to be scripted after the episode started: `env.set_mask_only(agents)` skips it
  from the next observation on. The ones it already has stay full. Seats only join: one
  skipped once stays skipped until the next reset, and the same refusals apply from then on.

`tests/test_mask_only.py` holds all of it, on a builder with every option on and on
`EntityListObsBuilder`, for either seat skipped.

### The same fields without an engine

Most of the vector is what a player remembers, not what the board shows. Four published
names let code outside the env compute those fields with no engine running: for recorded
matches, for a bot playing through a client, for any tool that has a log of plays. The
env computes its own vector through the same four, so the numbers match by construction.

* `MatchMemory.start(tick, own_elixir_milli, enemy_elixir_milli, own_hand, next_card)`
  begins a match from what a player sees at its start.
* `MatchMemory.advance(tick, regular_ticks, overtime, own_plays, enemy_plays)` moves it
  to `tick` through the plays since the last call, each a `(tick, card)` pair. A play
  inside the interval splits the regeneration at its tick. The env's `observe` calls
  the same method, dating every play at the previous observation, because the engine
  pays a command before the step's first tick. Ability presses (a hero's, a champion's)
  go in as the optional `own_presses` and `foe_presses`, each a `(tick, elixir)` pair:
  paid from the bar like a play, and no play.
* `MatchClock.at(tick)` is the clock of a match still running at `tick`, from the rules.
  `MatchClock.of(state)` is the clock an engine reports.
* `fair_fields(memory, clock, hand, next_card, own_elixir_milli, cards, max_mana)`
  returns every fair field except the four the board decides (`BOARD_FIELDS`: tower
  hitpoints, crowns, awake kings), by name, as `FAIR_FIELDS` lists them.
  `build_vector` calls it for those fields.

The caller supplies what a player sees anyway: the own hand, the next card and the
own bar. Rules a caller has to get right:

* A play at tick p is paid before tick p runs. An observation at tick T sees the plays
  made before T.
* `own_ticks_since_play` counts from the observation that first showed the play, not
  from the play. That is what the env has always recorded.
* `MatchMemory.unaffordable` counts plays the counted bar could not pay, (own, enemy).
  It stays at zero on an engine's own log. Anywhere else it means a missing play or a
  different elixir law.

`tests/test_fair_fields.py` plays battles on MockEngine and RustEngine, dates every
accepted play, and compares every field with the env's vector at every step, for both
seats. It also holds `MatchClock.at` to the engine's clock at every step. The battles
cover a full turn of both queues, spells in flight, the switch to 2x, the exact tick
regulation ends, ticks past 4800, gaps of 1 to 13 ticks, and a seat that leaks at a
full bar. Plays dated one tick late must fail, and so must an overtime rule one tick
late. When `fair_fields` was split out of `build_vector`, every vector the builders
wrote over those battles was compared byte for byte before and after, on both engines.

**The whole surface such a caller may rely on**, because it is more than the four names
above. From `royalegym.obs`: `MatchMemory(num_cards, law)` with `bind(cards)`, `start`,
`advance` and `show_own_hand(hand, next_card)`, and the attributes `tick`, `own_fine`,
`foe_fine` and `unaffordable`; `MatchClock`, `fair_fields`, `FAIR_FIELDS` and
`BOARD_FIELDS`. From `royalegym.protocol`: `ElixirLaw.load(calibration)` and
`ElixirLaw.to_milli(fine)`, `default_calibration()`, `CardInfo`, `DECK_SIZE` and
`HAND_SIZE`. `tests/test_fair_fields.py` names every one of them, so renaming or removing
any fails this repo's own suite, not only a caller's.

---

## 5. `EntityListObsBuilder`

For attention / transformer policies. `entities [N, 18 + n + 1]`, `spells [M, 14 + n]`,
plus the same `vector`, `action_mask` and `mask_planes`. Column names are in
`ENTITY_FEATURE_NAMES` and `SPELL_FEATURE_NAMES`; the full per-column meaning is in
the class docstring.

### Appended columns (each flag off by default)

Six flags append columns after the card one-hot, in this order, so no existing column moves
(`ENTITY_EXTRA_COLUMNS` names each one with its bounds; the `entities` Box carries every
column's own bounds, and signed ones are `[-1, 1]`):

| flag | columns | meaning |
|---|---|---|
| `unit_motion` | `has_prev`, `dx`, `dy` | motion since the seat's last observation, as the velocity planes measure it (tiles per 5 ticks, each axis clipped to 3), / 3; `has_prev` 0 for a unit not seen last time |
| `unit_stats` | `log_max_hp`, `shield`, `has_target`, `target_dx`, `target_dy` | ln(1 + max_hp) / 16; shield hp / 1000; the current target's own-frame offset in tiles / 10 |
| `unit_status` | `status_underground` ... `status_grounded` | one column per status bit (`STATUS_BIT_NAMES`) |
| `unit_actions` | `charge`, `ability_ticks`, `attack_idle`, `attack_windup`, `attack_fire`, `facing_x`, `facing_y`, `has_dest`, `dest_dx`, `dest_dy` | charge permille / 1000; ability ticks / 200; the attack phase one-hot; facing as an own-frame unit vector; a tunneller's landing point, own-frame offset in tiles / 20 |
| `unit_buffs` | `buff_left_0` ... `buff_left_5` | each buff slot's time left / 10 s, the most time left first (ties: the lower id); the slot's id is in the `entity_buffs` key |
| `unit_extras` | `spawn_clock`, `spawn_wave_left`, `dash_standing`, `dash_dashing`, `dash_ticks`, `speed`, `hit_speed`, `jumping` | a spawner's clock / 15 s and the units its wave still has to put down / 8; the dash state one-hot and the ticks to the dash (or to a Mega Knight's blow) / 20; (speed % - 100) / 100 and (hit speed % - 100) / 100 from buffs, so 0 is unbuffed and -1 frozen; 1 while leaping the river |

**`entity_buffs [N, 6]`** (uint8, with `unit_buffs`): each row's buff ids, in the same row order
as `entities`, 0 for an empty slot. An id is 1 + a place in the buff vocabulary: the member names
of the engine's `buff_kinds()`, sorted. A kind can be a `|` group of buff rows the engine treats
alike: the card table gives them identical values and the same death unit, and from royalesim
0.1.67 every ignore list names all of them or none. It writes the id of whichever member comes
first. `buff_names=[...]` pins the vocabulary (any order, extra names allowed), and an engine with
a member the pin lacks is refused by name; the builder's `config()` carries the vocabulary it
bound to, so a checkpoint pins it.
The engine keeps at most 4 buffs on a unit; past 6, the least time left is dropped and counted in
`buffs_dropped[team]`.

`unit_extras` asks the engine for its extra unit values when the builder binds
(`RustEngine.set_entity_extras`, `EntityState.spawn_ms` ... `jumping`, royalesim 0.1.53 on).
royalesim 0.1.71 also sends `EntityState.spawn_speed_pct`, the percent a unit's buffs make the
step of its spawn and payout clocks. No column reads it, since the buffs that set it are in
`unit_buffs`, so the columns are the same on any engine from 0.1.53.
`unit_stats`, `unit_status`, `unit_actions`, `unit_buffs` and `unit_extras` read values MockEngine
does not report and refuse an engine that says none. `unit_motion` keeps one track per seat (as the velocity planes
do), saved with a snapshot. The sort key takes every appended value, so twins differing only
there still sort by what is seen. `entities_dropped[team]` and `spells_dropped[team]` count the
rows the last build of that seat had no room for (the default `max_entities` is 96; a
crowded board needs about 128).

Rows are sorted by a key made of **every field the row is built from**, so two rows
that tie are identical and the order is seat-invariant whatever order the engine
listed them in.

The only reveal here is the aim point. Columns 9 and 10 are the aim of the **viewer's
own** spells and are 0 on an enemy row; `Reveal.enemy_spell_aim` **appends two more
columns** for the opponent's, so the space really does change width.

The sort key puts the aim **last**, and that is not cosmetic. Row order is observable
(it decides whose delay and hit count appear first), and the key must still name every
field a row is built from, so the aim cannot leave it. With the aim ranked early, two
enemy spells alike in everything visible came out in an order set by where they were
going. Two states differing *only* in two hidden aim points gave delay columns
`[0.03, 0.07]` and `[0.07, 0.03]`. With the aim last, hidden data can only order rows
whose every visible field ties, and those rows write the same numbers. A test and a
plant hold this.

---

## 6. Ground truth

The observation is built from `BattleState`, which is whatever the engine reports
(`royalegym/protocol.py`). Where a channel is described as matching the live game, the
comparison is against traces recorded by RoyaleLive, the client instrument that
records ground-truth traces from the real game.

MockEngine resolves spells inside a tick and models no status effects, so on it the
spell and stun channels and the `spells` array are always zero. The Rust engine's
tests are where those channels are exercised on real battles.
