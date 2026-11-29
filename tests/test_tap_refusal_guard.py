"""placement.TAP_REFUSAL (a royalesim setting after 0.1.59): which troop and building taps are
refused, and which are moved.

``touched_cells``: a tap is judged by every half-cell it touches and by its territory, the rule
the action mask implements. ``client16635_own_cell`` (client 16.635) refuses a tap only on its own
water or no-deploy half-cell and moves every other illegal one; the mask does not implement it yet.
So the mask's rules read the key and know only ``touched_cells``: a ledger at the other arm is
refused by ``DeployRules.load``, and a ``calibration_overrides`` entry selecting it is refused by
RustEngine (the key is read and not followed, ``OVERRIDE_FOLLOWED``), rather than the core moving
taps the mask still refuses.

SKIPS
    The engine test skips without the engine. It runs on royalesim 0.1.59 too, whose ledger has no
    such key: the mask's rules read it all the same (``_ReadRecorder`` records a read before the
    lookup), so the override is refused by the same guard there.
"""

from __future__ import annotations

import json

import pytest

from royalegym.mock_engine import MockEngine
from royalegym.protocol import (
    TAP_REFUSAL,
    TOUCHED_CELLS,
    Calibration,
    DeployRules,
    default_calibration,
)
from royalegym.rust_engine import CORE_IMPORT_ERROR, OVERRIDE_FOLLOWED, core_available

KEY = "placement.TAP_REFUSAL"
OWN_CELL = "client16635_own_cell"


def _ledger(arm: str | None = None) -> Calibration:
    """The default ledger with placement.TAP_REFUSAL at ``arm``, or without the key."""
    raw = json.loads(json.dumps(default_calibration().raw))
    placement = raw.setdefault("placement", {})
    placement.pop("TAP_REFUSAL", None)
    if arm is not None:
        placement["TAP_REFUSAL"] = {"value": arm}
    return Calibration(raw)


def test_the_mask_implements_the_touched_cells_rule_only():
    assert TAP_REFUSAL == (TOUCHED_CELLS,)
    assert DeployRules.load(_ledger()).tap_refusal == TOUCHED_CELLS, (
        "an engine without the key judged a tap by every cell it touches"
    )
    assert DeployRules.load(_ledger(TOUCHED_CELLS)).tap_refusal == TOUCHED_CELLS
    with pytest.raises(NotImplementedError, match="TAP_REFUSAL"):
        DeployRules.load(_ledger(OWN_CELL))
    assert MockEngine().rules().tap_refusal == TOUCHED_CELLS


def test_an_override_of_the_key_is_refused_not_followed():
    """Followed, the override would reach the mask's rules and fail there; refused, it never
    reaches the core. Either way not silently run: the key must stay out of the followed set."""
    assert KEY not in OVERRIDE_FOLLOWED


@pytest.mark.skipif(not core_available(), reason=str(CORE_IMPORT_ERROR))
def test_the_engine_refuses_an_override_to_the_own_cell_rule():
    from royalegym.rust_engine import RustEngine

    assert RustEngine().rules().tap_refusal == TOUCHED_CELLS
    with pytest.raises(ValueError, match="the action mask's rules read those keys"):
        RustEngine(calibration_overrides={KEY: OWN_CELL})
