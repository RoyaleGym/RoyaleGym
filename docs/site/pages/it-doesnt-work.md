# It Doesn't Work

Find the message you see, then do what it says underneath. The messages are grouped by when
they happen. If yours isn't here, ask on [Discord](https://discord.gg/we3z5SWdNj)<span data-discord-online=" ({n} online now)" hidden></span> and paste the
**whole** message, plus the command you ran.

## While Installing

### `python` is not recognized, or the Microsoft Store opens

You see one of these on Windows:

```text
python : The term 'python' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

```text
Python was not found; run without arguments to install from the Microsoft Store, or disable this shortcut from Settings > Manage App Execution Aliases.
```

Python isn't installed, or Windows can't find it. Run the installer from
[python.org](https://www.python.org/downloads/windows/) again and **tick "Add python.exe to
PATH"** on its first screen. Then close PowerShell, open a new one, and try again.

### `command not found: python` or `externally-managed-environment` (Mac, Linux)

You see one of these on a Mac or Linux:

```text
zsh: command not found: python
Command 'python' not found, did you mean: command 'python3'
error: externally-managed-environment
```

The virtual environment isn't on, so there's no plain `python` or `pip`. Turn it on:
`cd royale`, then `source venv/bin/activate`. Your prompt then starts with `(venv)`, and
`python` and `pip` work.

### `running scripts is disabled on this system`

You see this when you turn on the virtual environment on Windows, if you skipped the first
command in step 3 of [Install](install.md#3-make-a-folder-for-your-bot):

```text
.\venv\Scripts\Activate.ps1 cannot be loaded because running scripts is disabled on this system.
```

PowerShell blocks scripts until you allow them for your account. Run this once, and type `Y`
when it asks:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

It only changes a setting for your own account, needs no admin password, and lets PowerShell run
scripts that are on your own computer. Then run `.\venv\Scripts\Activate.ps1` again.

### `zsh: no matches found: royalegym[all]`

You left out the quotes. Copy the install line from [Install](install.md#5-install-royalegym)
whole, quotes included.

### `requires a different Python`

You see something like:

```text
ERROR: Package 'royalegym' requires a different Python: 3.11.9 not in '>=3.12'
```

Your Python is too old. Install Python 3.12 (step 1 of [Install](install.md)), then make the
virtual environment again (step 3).

### `Failed to build 'pygame'`, or no version of `pygame`

You see one of these in step 5, often after a wall of red text:

```text
Failed to build 'pygame'
ERROR: Could not find a version that satisfies the requirement pygame>=2.6
```

You used an older install line. Its viewer needs `pygame`, which doesn't install on Python 3.14.
The viewer now uses `pygame-ce`, which does. Copy the install line from step 5 of
[Install](install.md#5-install-royalegym) again, with its copy button.

### `Could not find a version that satisfies the requirement torch`

- **On a Mac with an Intel processor**, the message ends with `(from versions: 2.2.0, 2.2.1,
  2.2.2)`. PyTorch no longer makes a version for Intel Macs that RoyaleGym can use, so it doesn't
  install there. You need a Mac with Apple silicon, or a Windows or Linux computer.
- **Anywhere else**, your Python is probably newer than PyTorch supports yet. Check with
  `python --version`, install Python 3.12, make the virtual environment again (step 3), and
  repeat step 4.

### `Could not find a version that satisfies the requirement royalegym`

`pip` can't find a RoyaleGym for your Python. This guide uses Python 3.12: run
`python --version`, and if it isn't 3.12, go back to step 1 of [Install](install.md).
Check the name too: `royalegym`, with the quotes around `"royalegym[all]"`.

### `ReadTimeoutError` or `Read timed out` while downloading

The first install downloads PyTorch, about 2.5 GB, and on a slow connection `pip` can give up
waiting. Run the same line again with `--timeout 120` at the end, which gives each read two
minutes instead of fifteen seconds. For step 5 of [Install](install.md#5-install-royalegym):

```
pip install "royalegym[all]" --timeout 120
```

Whatever already finished downloading isn't fetched again.

### `pip` is not recognized

Put `python -m` in front of `pip`: `python -m pip install ...` works the same as `pip install ...`.

## When You Run Something

### `No module named 'royalegym'`

```text
ModuleNotFoundError: No module named 'royalegym'
```

The virtual environment isn't on. Your prompt should start with `(venv)`. Go to your folder and
turn it on:

=== "Windows"

    ```powershell
    cd royale
    .\venv\Scripts\Activate.ps1
    ```

=== "macOS and Linux"

    ```bash
    cd royale
    source venv/bin/activate
    ```

### `can't open file ... quickstart.py`

```text
can't open file 'C:\Users\you\royale\quickstart.py': [Errno 2] No such file or directory
```

Python can't find the file. Either you're in a different folder, or the file has another name.

- Run `dir` (Windows) or `ls` (Mac, Linux) to see the files in this folder. If `quickstart.py`
  isn't there, go to your folder with `cd royale`, or make the file again from the terminal as
  in [step 1 of the Quick Start](quickstart.md#1-make-the-quickstart-file).
- If you see `quickstart.py.txt`, rename it: `ren quickstart.py.txt quickstart.py` on Windows,
  `mv quickstart.py.txt quickstart.py` on a Mac or Linux.

### `Cannot find path ... royale\royale` or `cd: no such file or directory: royale`

You ran `cd royale` while you were already in the `royale` folder. Nothing broke: your prompt
already shows `royale`, so skip the `cd` line.

### `SyntaxError`, `IndentationError` or `NameError` after you changed the file

```text
SyntaxError: invalid syntax
IndentationError: unexpected indent
NameError: name 'HogRider' is not defined
```

A change you made to `quickstart.py` broke how Python reads it. The message says which line.
The usual causes:

- A card name lost its quotes: write `"HogRider"`, not `HogRider`.
- Curly quotes (`“ ”`) instead of straight ones (`"`). Python says `invalid character '“'`.
  Retype them. On a Mac, turn off Edit > Substitutions > Smart Quotes in TextEdit.
- A comma is missing between two names, or a bracket `[` `]` or `(` `)` is missing.
- The spaces at the start of a line changed. Every line inside `build_env` starts with exactly
  four spaces, and the lines inside `CombinedReward([` ... `])` with eight.
- A name you added isn't imported: add it to the `from royalegym import ...` line.
- A class you pasted from another page (your own reward, for example) is below `build_env` or
  missing. Paste it above the line `def build_env():`.

If you can't find it, copy the file from the [Quick Start](quickstart.md) again and redo your
change.

### `unexpected character after line continuation character` on line 1 (Mac)

```text
SyntaxError: unexpected character after line continuation character
```

TextEdit saved the file as formatted text, not plain text. Delete it with `rm quickstart.py`,
then make it again with `touch quickstart.py` and `open -e quickstart.py`, and paste again. Or
in TextEdit, choose Format > Make Plain Text before you save.

### `The battle engine ... is not installed`

The engine wasn't installed with RoyaleGym. Run the install line from step 5 of
[Install](install.md#5-install-royalegym) again.

### `names '...', which this engine's catalogue of ... cards does not have`

```text
ValueError: decks[0] names 'Archers', which this engine's catalogue of 143 cards does not have (close: Archer, SuperArcher, EliteArcher). A deck can only use cards engine.cards() lists.
```

A card name in your deck is spelled the way the game shows it, not the way RoyaleGym writes it.
Use one of the names after `close:`. Names have no spaces (only `Elixir Collector` keeps its
space), and a few differ: `Archer` is the Archers card, `Log` is The Log. The full list is in
[Game Values](cheatsheets/game-values.md#names-that-differ-from-the-game). Code that uses
`make_env(deck=...)` says `no card named Archers` instead; the fix is the same.

### `... has no evolution that loads` or `... has no loadable hero form`

```text
ValueError: HogRider has no evolution that loads
ValueError: Log has no loadable hero form: the table carries none
```

That card has no evolution, or no hero, in RoyaleGym yet. In your `forms` line, change its `1`
or `2` back to `0`, and play the normal card. (With `make_env`, take it out of `evolved=[...]`
or `heroes=[...]`.) The cards that have one are listed in
[Game Values](cheatsheets/game-values.md#evolutions-and-heroes).

### `snapshot was saved against different card data`, `the memory was saved under another calibration` or `the memory's counts ran on other elixir laws`

```text
ValueError: snapshot was saved against different card data (another royalesim release or card table): make it again with this release
ValueError: the memory was saved under another calibration, whose elixir laws its counts followed, by royalegym 0.1.27 or earlier, which kept the calibration's digest rather than its laws: save it again with this engine
ValueError: the memory's counts ran on other elixir laws than this builder's (law.cap_fine, law.gain_2x, law.gain_3x, law.scale differ), so they would not be this engine's counts: save it again with this engine
```

Your snapshots, or the bank of them in your file, were saved on an engine the one you have now
can't carry on from. The fix is the same for all three. Run the code that saved your starts
(`env.snapshot()` and `save_snapshots(...)`) again on the engine you have now.
[Starting From a Saved Moment](clash-royale/configuration-objects/state-mutators.md#starting-from-a-saved-moment)
shows how.

- **The first** means the card data changed. royalesim 0.1.44 changed it, and 0.1.57 changed it
  again, so nothing saved on 0.1.56 or older loads on 0.1.57 or newer, whichever royalegym saved
  it. royalesim 0.1.61 changed the 16.635 card table's data, so anything saved on that table
  (`client160635007_20261103`) on 0.1.60 or older doesn't load on 0.1.61; saves on the default
  table still do. royalesim 0.1.64 changed it again (the Arrows' volley), so nothing saved on
  0.1.63 or older loads on 0.1.64 or newer. royalesim 0.1.67 changed the card data on every
  table (splash shots), so nothing saved on 0.1.66 or older loads on 0.1.67 or newer, and
  royalesim 0.1.69 changed it on every table again, so nothing saved on 0.1.68 or older loads on
  0.1.69 or newer. royalesim 0.1.70 brought the game's December balance changes to the 17.456
  tables (`client="17.456"` and `"17.456-20261207"`), so a save on those made on 0.1.69 or older
  doesn't load on 0.1.70; saves on the other tables still do. A battle saved with `save_state()`
  is refused the same way.
- **The second** means the bank was saved by royalegym 0.1.27 or older, under other engine
  settings. Such a bank loads only under the settings it was saved under, and most royalesim
  releases change some, so save it again after you upgrade.
- **The third** means the elixir rules changed: how fast the bar fills, its cap and overtime,
  and with `elixir_income` the payouts. The brackets name the ones that differ. Only a bank saved
  by royalegym 0.1.28 or newer can give it.

A bank saved by royalegym 0.1.28 or newer keeps loading after you upgrade royalesim, as long as
the card data and the elixir rules stay the same: one saved on royalesim 0.1.45 still loaded on
0.1.54. royalesim 0.1.57 changed the card data, so save your banks again on it, and again on
0.1.61 if they use the 16.635 card table. royalesim 0.1.62 refuses every save from 0.1.61 or
older, and 0.1.65 refuses more: [the next message](#was-removed-in-royalesim-0162-or-0165)
says why. royalesim 0.1.64 changed the card data, and 0.1.67 changed it on every table, so
save your banks again on 0.1.67, and again on 0.1.69, which changed it on every table again. From
royalesim 0.1.65 a save also loads only on the card table it ran:
[`snapshot was saved on card table`](#snapshot-was-saved-on-card-table-client15535) explains it.

### `... was removed in RoyaleSim 0.1.62` or `0.1.65`

```text
ValueError: snapshot: targeting.TAUNT_ENDS_WAIT = waits was removed in RoyaleSim 0.1.62 (it ran an older client's mechanics; the engine models client 16.635 only): the value that remains is client16402_taunt_ends_wait
ValueError: the overridden ledger does not load: targeting.TAUNT_ENDS_WAIT = waits was removed in RoyaleSim 0.1.62 (it ran an older client's mechanics; the engine models client 16.635 only): the value that remains is client16402_taunt_ends_wait
ValueError: client "15.535.29": its own mechanics were removed in RoyaleSim 0.1.62; the known clients are "16.635", "17.456", "17.456-20261207"
ValueError: snapshot: pathfinding.ICE_CUBE_REPLAN = client16635_ground_replan was removed in RoyaleSim 0.1.65 (client 16.635's own battles refuted it): the value that remains is client16635_occluder_box; this release cannot restore a battle that ran it, so make the save again with this release
ValueError: the overridden ledger does not load: cards.CARD_TABLE = client160402017_20261019 was removed in RoyaleSim 0.1.65 (it was the 16.402 client's card table; the engine models client 16.635 only): the value that remains is client160635007_20261103, the current client's table (name it instead, or leave cards.CARD_TABLE out)
```

From royalesim 0.1.62 the engine plays no game version older than 16.635. The settings that only
older versions used are gone, and 0.1.65 removed a few more, with the 16.402 client's two card
tables from October (`client160402017_20261006` and `client160402017_20261019`).

- **`snapshot:`** at the start means your bank, or a battle saved with `save_state()`, ran a
  removed setting or table: every save from royalesim 0.1.61 or older, and some newer ones. None
  of them loads, under any setting. Run the code that saved them again on the engine you have
  now.
- **`the overridden ledger does not load:`** means one of your `calibration_overrides` picks a
  removed value. Drop that override, or use the value the message says remains. For a removed
  card table that is the 16.635 one, which is also the default, so you can leave
  `cards.CARD_TABLE` out.
- **`client "15.535.29"`** (or `"16.402"`) means your code asks for an older game version with
  `make_env(client=...)`. Leave `client` out to play 16.635, or name a version the message
  lists: `"17.456"` plays the 17.456 card table, and `"17.456-20261207"` (from royalesim 0.1.68)
  the Season 90 table, which adds the Evo Archer Queen.

### `snapshot was saved on card table client15535 ...`

```text
ValueError: snapshot was saved on card table client15535 (cards-15535.1) (the 15.535.29 table: every save made by RoyaleSim 0.1.64 or older with no cards.CARD_TABLE chosen ran it), and this Battle runs card table client160635007_20261103 (cards-160635007-20261103.3): a save is restored only on the table it ran. To load it, build the Battle with calibration_overrides={"cards.CARD_TABLE": "\"client15535\""}
```

From royalesim 0.1.65 a battle with no card table chosen runs the 16.635 table, and a save loads
only on the table it was saved on. Saves made before that, with no table chosen, ran the older
15.535 table.

- The simple fix: save your starts again on the engine you have now.
- A bank saved on the 15.535 table on royalesim 0.1.69 or newer loads into an engine on that
  table: `RustEngine(calibration_overrides={"cards.CARD_TABLE": "client15535"})` (RoyaleGym
  takes the plain name; the message shows royalesim's own form, in JSON quotes).
- A bank saved on royalesim 0.1.68 or older doesn't load either way, because 0.1.69 changed the
  card data on every table. The message says so, and names no override:

    ```text
    ValueError: snapshot was saved on card table client15535 (...): a save is restored only on the table it ran, and on that table this one is refused too: snapshot was saved against different card data (another royalesim release or card table): make it again with this release
    ```

    On its own table it is refused as `snapshot was saved against different card data`. Save
    it again.
- It works the other way too: a bank saved on the 16.635 table doesn't load into an engine on
  `client15535`. If it was saved on 0.1.69 or newer, the message names the 16.635 table's
  override.
- The Season 90 table is a table of its own too: a bank saved under `make_env(client="17.456")`
  doesn't load under `client="17.456-20261207"`, or the other way round. The message names
  `royalesim.client_arms(...)` with the client the bank was saved under (`"17.456"` or
  `"17.456-20261207"`); in RoyaleGym that is `make_env(client=...)` with the same name.

### `the saved memory never tracked it`

```text
ValueError: this builder shows each unit's motion (unit_velocity or unit_motion), and the saved memory never tracked it: it was saved by a builder without it. Save the snapshot with the builder you train on.
```

Your observation builder has `unit_velocity=True` (or the entity list's `unit_motion=True`), and
your bank was saved by a builder without it. Save your starts again with the builder you train
on, as
[Starting From a Saved Moment](clash-royale/configuration-objects/state-mutators.md#starting-from-a-saved-moment)
shows.

### `TERRITORY_MODEL='enemy_tower_no_deploy_rects_open_bridge'`

```text
NotImplementedError: TERRITORY_MODEL='enemy_tower_no_deploy_rects_open_bridge': only ('enemy_tower_no_deploy_rects',) is implemented
```

Your engine is royalesim 0.1.21 or newer, and your RoyaleGym is 0.1.18 or older. That engine lets
troops onto a lane's bridge once that lane's enemy princess tower has fallen, and the older
RoyaleGym doesn't know the rule yet. Update RoyaleGym too:

```
pip install --upgrade "royalegym[all]"
```

### `build_env must be a function defined at the top level of a module`

The trainer finds `build_env` again by its name, so it must be a normal `def build_env():` at the
left edge of your file. Not inside another function, and not a `lambda`.

### A long red message ending in `KeyboardInterrupt`

You pressed Ctrl+C twice, or while it was still starting up. That's how Python says "you stopped
me", and nothing is broken. Your bot keeps everything up to its last `checkpoint` line; run the
same command again to carry on. Next time, press Ctrl+C once and wait: it saves before it stops.

### `holds a run started with another network, environment or opponent setup`

```text
runs\quickstart holds a run started with another network, environment or opponent setup, so this one cannot carry it on. Use the settings it was started with, or give this run another save_dir. What differs:
```

The bot in that folder was trained under something you've since changed, and it can't carry on
under the new one. The usual causes: the opponent (`"random"` to `"self"`), `n_envs`, the network
size, what the bot sees (the observation line), its moves (for example `ability_buttons=True`),
or the software under it: a new graphics card setup, a new PyTorch, or a RoyaleGym update. A
royalesim update that changes the default card table counts too, as 0.1.65 did: its table has
two fewer cards, so what the bot sees changes shape. To carry on a bot from before it, build its
engine with `RustEngine(calibration_overrides={"cards.CARD_TABLE": "client15535"})`.

Give `save_dir` a new name to start a new bot, or put back what you changed to carry on the old
one. Your old bot stays in its folder either way.

### `already holds a run`

```text
runs\quickstart already holds a run (metric rows). A fresh start here would begin at iteration 1 and write over its checkpoints.
```

The run in that folder stopped before its first `checkpoint` line, so there's nothing to carry
on. Delete the folder (`Remove-Item -Recurse runs\quickstart` in PowerShell,
`rm -r runs/quickstart` on a Mac or Linux) and run it again.

If the message instead says `Pass resume=True to carry it on`, you set `resume=False` and the
folder already has a bot in it. Give `save_dir` a new name, or remove `resume=False`.

### `holds a run with no checkpoint yet` or `is not a saved bot`

```text
runs\quickstart holds a run with no checkpoint yet: train it longer
runs\hog is not a saved bot, a run's folder or one of its checkpoints
```

`watch.py` couldn't load a bot. The first means training hasn't saved yet: let it run until it
prints a `checkpoint` line, or stop it once with Ctrl+C, which saves. The second means the folder
name in `watch.py` is wrong: use the same name as `save_dir` in `quickstart.py`.

### `the commit of the package providing these sections cannot be named`

You have RoyaleGym 0.1.3, where starting a bot from a saved one (RoyaleImitate's `warm_start`)
didn't work from a normal install. 0.1.4 fixes it: update with the line in
[What happens when Clash Royale updates?](faq.md#what-happens-when-clash-royale-updates)

### `the engine refused ... command(s) the mask allowed`

Training stops with a long error message that ends like this:

```text
royalelearn.coordinator.DeployRefused: the engine refused 1 command(s) the mask allowed (cycle 412, slot 7)
```

RoyaleGym 0.1.16 and older let your bot try to play cards after a tied overtime ran out, while
the tiebreak decided the match. The game takes no plays then, so the engine refused them, and
training stopped. RoyaleGym 0.1.17 fixes it.

RoyaleGym 0.1.17 and older also let your bot press the Hero Mega Minion's ability too early. It's
ready only a while after the hero appears, and only while it has a target. RoyaleGym 0.1.18 fixes
it. Update:

```
pip install --upgrade "royalegym[all]"
```

A bot can't carry on training across an update, so start it again with a new `save_dir`.

### The computer gets very slow, or runs out of memory

Training uses a lot of memory (RAM): the quickstart's settings can use around 10 GB, and more on
a computer without a graphics card. Close other big programs. If it still runs out, make it
smaller in `quickstart.py`: lower `n_envs` (for example to `8`) and `steps_per_update`,
`ppo_batch_size` and `ppo_minibatch_size` (for example to `4_096`, `4_096` and `512`), with a
new `save_dir`.

## The Graphics Card

### PyTorch can't see my graphics card

The trainer prints:

```text
No GPU that torch can use was found, so this trains on the CPU, which is much slower. With an NVIDIA card, install torch with CUDA (see Install).
```

**On a Mac, this is normal.** A Mac has no NVIDIA card, so it always trains on the processor.
Don't run the commands below on a Mac.

Elsewhere, training works, but very slowly.

=== "Windows"

    This almost always means the wrong PyTorch got installed. Swap it for the one that uses
    your card:

    ```powershell
    pip uninstall -y torch
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    ```

    Still not working? Update your NVIDIA driver with the NVIDIA App or from
    [nvidia.com/drivers](https://www.nvidia.com/drivers), then restart your computer.

=== "Linux"

    Run `nvidia-smi`. The driver version in its top line must be 580 or newer. To update it on
    Ubuntu, run `sudo ubuntu-drivers install`, then restart.

Check that this now prints `True`:

```
python -c "import torch; print(torch.cuda.is_available())"
```

GTX 10-series and older cards don't work with this PyTorch. From royalelearn 0.5.17 training
then runs on the processor by itself (see the next entry). After you fix
the graphics card, a bot you started on the processor can't carry on: start a new one with a new
`save_dir`.

### `no kernel image is available for execution on the device`

Training stops at the start, after a warning about your graphics card:

```text
UserWarning: NVIDIA GeForce GTX 970 with CUDA capability sm_52 is not compatible with the current PyTorch installation.
...
torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

Your graphics card is too old for the PyTorch that RoyaleGym uses. It needs a GTX 16-series, an
RTX 20-series or anything newer. The GTX 10-series and older can't run it.

Train on the processor instead. It works, but much more slowly. Update RoyaleLearn:

```
pip install --upgrade royalelearn
```

From 0.5.17, `device="auto"` moves to the processor by itself on such a card, and says so:

```text
Your graphics card (NVIDIA GeForce GTX 970, sm_52) is too old for this PyTorch, which runs on sm_75 and newer, so this trains on the CPU, which is much slower.
```

Or, on any version, change `device="auto"` to `device="cpu"` in your file. Either way, the run
that stopped can't carry on, so delete its folder (`runs/quickstart` in the Quick Start) or give
`save_dir` a new name, then run the file again.

### Not enough graphics memory

You see this when training starts, or it stops with `CUDA out of memory`:

```text
one minibatch of 2048 peaked at ... MB of device memory and only ... MB was free
torch.OutOfMemoryError: CUDA out of memory.
```

Close games and other programs that use the graphics card. If it still happens, lower
`ppo_minibatch_size` in `quickstart.py`. A starting point: `1_024` for a card with 8 GB, `512`
for 6 GB, `256` for 4 GB. The message calls it `ppo.minibatch_size`; it's the same setting. Leave
`doctor.vram_headroom_mb` alone.

### `Expected a torch.device with a specified index` (Windows)

Training stops as it starts, before the first battle:

```text
ValueError: Expected a torch.device with a specified index or an integer, but got:cuda
```

RoyaleLearn 0.5.5 to 0.5.7 stopped every training run on a Windows NVIDIA card this way.
RoyaleLearn 0.5.8 fixes it. Update RoyaleGym, which brings it:

```
pip install --upgrade "royalegym[all]"
```

### Training takes more and more of the computer's memory (Windows)

On Windows, when the graphics card's memory is full, Windows lends the card some of the
computer's own memory (RAM) instead of stopping. Over a long run, training could take gigabytes
of it that way, and the whole computer slows down.

RoyaleLearn 0.5.8 and newer stop at 80% of the card on Windows instead. Update RoyaleGym, which
brings it:

```
pip install --upgrade "royalegym[all]"
```

If training then stops with [Not enough graphics memory](#not-enough-graphics-memory), lower
`ppo_minibatch_size` as that entry says. To pick the limit yourself, add `vram_fraction` to the
`Learner(...)` in `quickstart.py`: a share of the card, such as `vram_fraction=0.7`, or
`vram_fraction=None` for no limit.

### Training is very slow

First check that PyTorch can see your graphics card (above).

The battles take turns on one processor core, so the processor never shows near 100% in Task
Manager. That's normal. Playing more battles at once (`n_envs`) lets the graphics card work on
many of them at the same time, which is why the quickstart plays 32. A faster processor core
helps more than more cores. `n_envs` is fixed for a run: to try another number, use a new
`save_dir`.

## The Viewer

### `royaleviser` is not recognized, or `command not found: royaleviser`

The virtual environment isn't on (see [No module named 'royalegym'](#no-module-named-royalegym)),
or the viewer isn't installed. Run the install line from step 5 of
[Install](install.md#5-install-royalegym) again.

### `module 'pygame' has no attribute 'init'`

You see this when you start the viewer:

```text
AttributeError: module 'pygame' has no attribute 'init'
```

You removed `pygame` after updating. The viewer now uses `pygame-ce`, and the two share one
folder, so removing `pygame` took `pygame-ce`'s files with it. Put them back, with the virtual
environment on:

```
pip install --force-reinstall pygame-ce
```

### The viewer window stays empty

The terminal says:

```text
royaleviser: waiting for a run on 127.0.0.1:9870 (to open a saved battle instead: royaleviser FILE)
```

The viewer is waiting for a training run to watch. Start training in another terminal, with
`viser=True` in your `Learner(...)`. The quickstart has it on already. The battle appears once
training starts playing.

### `royaleviser runs/` shows no battle

The terminal says something like `royaleviser: opening runs\quickstart\metrics.jsonl`. Training
doesn't save battles, so the viewer opened a training log instead. Save a battle with
[`watch.py`](quickstart.md#7-watch-a-whole-battle-later) and open that file:
`royaleviser my_bot_battle.msgpack`.

### `cannot stream to 127.0.0.1:9870 because something is already using it`

Only one training run at a time can stream to the viewer, and another one already is. Stop the
other run, or set `viser=False` in one of them. If you put a `ViserPublisher` in your
`build_env`, take it out and use `viser=True` on the `Learner` instead.

### `too many values to unpack` with an evolved card

A deck has an evolved card, and the viewer is open. Training stops with this, and so does
opening a saved battle that has an evolved card:

```text
ValueError: too many values to unpack (expected 3)
```

Without the viewer open, training isn't affected. RoyaleGym 0.1.16 and RoyaleViser 0.1.2 fix it.
Update RoyaleGym, which brings both:

```
pip install --upgrade "royalegym[all]"
```

### No window appears at all

The viewer needs a screen. On a computer with no screen, such as a server you reach over SSH:

- Save a battle with [`watch.py`](quickstart.md#7-watch-a-whole-battle-later), copy
  `my_bot_battle.msgpack` to a computer with a screen, and open it there with
  `royaleviser my_bot_battle.msgpack`.
- Or make a video of it on the server (on Linux, add `SDL_VIDEODRIVER=dummy` in front):

    ```
    python -c "from royaleviser.capture import capture; from royaleviser.sources import open_source; capture(open_source('my_bot_battle.msgpack'), 'my_bot.mp4')"
    ```
