# Playing on Nulls Royale

[Nulls Royale](https://nulls.gg/servers/nulls-royale/) is a fan-run server for Clash Royale.
With [RoyaleBot](https://github.com/RoyaleGym/RoyaleBot), a bot you made with RoyaleGym plays
real matches there, card by card. Two steps: train on the version Nulls runs, then play.

## 1. Train on the Nulls version

Nulls Royale runs game version 16.635 (its page offers 16.635.1), and so does RoyaleGym: its
rules and, from royalesim 0.1.65, its card values too. A bot you train with the
[Quick Start](../quickstart.md) already trains on the cards it will meet on Nulls. To check your
engine, compare its default with the older 15.535 card table:

```python
from royalegym import RustEngine, make_env

OLDER = {"cards.CARD_TABLE": "client15535"}
for overrides in (None, OLDER):
    env = make_env(engine=RustEngine(calibration_overrides=overrides))
    musketeers = next(card for card in env.engine.cards() if card.name == "ThreeMusketeers")
    print("15.535" if overrides else "default", musketeers.hitpoints)
```

```
default 906
15.535 883
```

If your default prints 883, your engine is older: `pip install --upgrade "royalegym[all]"`
gets you one whose default is the 16.635 table.

!!! tip "A bot you trained before royalesim 0.1.65"
    It was trained on the 15.535 card values, and it can't carry on under the new default: the
    16.635 table has two fewer cards, so what the bot sees changes shape. Start a new bot with a
    new `save_dir`, or keep the old one on its table: in `build_env`, change `RustEngine()` to
    `RustEngine(calibration_overrides={"cards.CARD_TABLE": "client15535"})`. If you followed
    this page's earlier tip and named `client160635007_20261103` there, that still works, and it
    is now the same as the default.

**How close is it?** The table is the game's own 16.635 card data. We haven't checked it against
battles recorded on Nulls yet, and Nulls can change cards in its own updates.

## 2. Play it with RoyaleBot

1. Download the Nulls Royale app (the `.apk` file) yourself from
   [Nulls' page](https://nulls.gg/servers/nulls-royale/). RoyaleBot supports Nulls Royale
   16.635.1, the version that page has now, and the earlier 15.535.13.
2. Follow [RoyaleBot's setup](https://github.com/RoyaleGym/RoyaleBot#1-prepare-the-game). It
   prepares your copy of the app, then `royalebot-play --bot <your bot's folder>` plays your
   bot in your matches.

Put **AI** or **Bot** in your in-game name, so the people you play know.
