# royalegym

The environment layer. This is the package you import to get a battle your bot can play in.

Everything on this page is generated from the docstrings in the code, so it cannot drift from
what the package actually does. If something here is wrong, the docstring is wrong. It covers
the main modules, not every one. `royalegym.evaluate`, which scores one bot against another,
and `royalegym.opponents`, the scripted opponents, are not on this page. Read their docstrings
in the code.

If you are looking for where to start rather than what a name does, read the
[Quick Start Guide](../quickstart.md) and the [Overview](../overview.md) first.

## The environments

::: royalegym.env
    options:
      members:
        - ClashParallelEnv
        - ClashGymEnv
        - ClashSelfPlayVecEnv

## The five pieces you swap

These are the parts you write. Each one is a base class with a working default already shipped,
so you can replace one and leave the other four alone.

::: royalegym.reward

::: royalegym.obs

::: royalegym.action

::: royalegym.state_mutator

::: royalegym.done_condition

## The engines

`RustEngine` is the real one. `MockEngine` is a pure-Python stand-in used to test RoyaleGym
itself. It reads the 2018 card tables from a RoyaleSim checkout's data folder, so a normal
install can't run it: use `RustEngine`.

::: royalegym.rust_engine

::: royalegym.mock_engine

## Recording and watching

::: royalegym.replay

::: royalegym.viser

## Self-play bookkeeping

::: royalegym.selfplay
