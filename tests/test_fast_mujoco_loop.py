"""The MuJoCo loop skips XPBD fiber forces; its outputs must not change."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from oraclarva.steering import AxialSteeringLarva, PlanarLinearField, load_axial_steering_config  # noqa: E402


def _run(forces_on_body, duration_s):
    config = json.loads(json.dumps(load_axial_steering_config()))
    config["parameters"]["body_engine"] = "mujoco"
    larva = AxialSteeringLarva(config)
    assert larva.coupling.forces_on_body is False
    larva.coupling.forces_on_body = forces_on_body
    return larva.run(
        PlanarLinearField(baseline=0.5, gradient_y_per_m=5000.0),
        duration_s=duration_s,
        record_trajectory_interval_s=0.01,
    )


def test_skipping_unused_fiber_forces_gives_the_identical_run():
    full, fast = _run(True, 1.5), _run(False, 1.5)
    assert max(max(v.values()) for v in full.side_peak_activation.values()) > 0.1  # muscles were active
    assert full.steering_active_force_samples > 0
    assert fast == full


def test_activation_path_keeps_the_spike_trace_check():
    config = json.loads(json.dumps(load_axial_steering_config()))
    config["parameters"]["body_engine"] = "mujoco"
    larva = AxialSteeringLarva(config)
    ids = larva.coupling.projection.mapped_fiber_ids
    frame = type("Frame", (), {"time_s": 0.0, "activations": {**dict.fromkeys(ids, 0.0), ids[0]: 0.5}})()
    with pytest.raises(ValueError, match="earlier source spike"):
        larva.coupling.step(frame, last_source_by_fiber={}, last_spike_time_s_by_fiber={})


def _row(job):
    if job == 2:
        raise RuntimeError("run failed")
    return {"job": job}


def test_run_jobs_saves_each_row_and_keeps_job_order(tmp_path):
    from run_brain_odor_navigation import run_jobs

    out = tmp_path / "x" / "report.json"
    with ThreadPoolExecutor(2) as pool:
        assert run_jobs(pool, _row, [3, 1, 0], out) == [{"job": 3}, {"job": 1}, {"job": 0}]
        with pytest.raises(RuntimeError, match="run failed"):
            run_jobs(pool, _row, [2, 1], out)
    assert [json.loads(x) for x in out.with_name("report.json.partial.jsonl").read_text().splitlines()] == [{"job": 1}]
