"""Step 51: forward-only wave delay and the brain-driven crawl readout."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from oraclarva.axial import forward_intersegmental_delay_s  # noqa: E402
from oraclarva.steering import AxialSteeringLarva, load_axial_steering_config  # noqa: E402


def _synapse_delays(**overrides):
    config = json.loads(json.dumps(load_axial_steering_config()))
    larva = AxialSteeringLarva(config, axial_parameter_overrides=overrides)
    ids = larva.protocol.index_by_id
    by_pair = {(s.pre, s.post): s.delay_steps for out in larva.protocol.network.outgoing for s in out}
    forward = by_pair[ids["mechanosensory:shortening:A4"], ids["premotor:A27h:A3"]]
    backward = by_pair[ids["premotor:A18b:A3"], ids["premotor:A18b:A4"]]
    return forward, backward


def test_forward_delay_defaults_to_the_shared_delay_and_leaves_the_backward_chain():
    assert _synapse_delays() == (590, 590)
    assert _synapse_delays(forward_intersegmental_delay_s=0.44) == (440, 590)
    with pytest.raises(ValueError, match="forward intersegmental delay"):
        forward_intersegmental_delay_s({"intersegmental_delay_s": 0.59, "forward_intersegmental_delay_s": 0.0})


def test_forward_cycles_need_every_segment_once_in_order():
    from run_brain_crawl import forward_cycles

    full = {"A6": [0, 900, 5000, 10000], "A5": [600, 5600, 10600, 15600], "A4": [1200, 6200, 11200],
            "A3": [1800, 6800, 11800], "A2": [2400, 7400, 12400], "A1": [3000, 8000, 13000]}
    assert forward_cycles(full) == ([(600, 5600), (5600, 10600), (10600, 15600)], 0)
    stalled = {**full, "A2": [2400, 12400], "A1": [3000, 13000]}  # second wave stops at A3
    assert forward_cycles(stalled) == ([(600, 5600), (10600, 15600)], 1)
    swapped = {**full, "A1": [2300, 8000, 13000]}  # A1 before A2 in the first wave
    assert forward_cycles(swapped) == ([(5600, 10600), (10600, 15600)], 1)
