"""Touch v5 timing and forward-wave audit on the native reference loop."""
from pathlib import Path
import argparse
import json
import subprocess
import tempfile

import numpy as np

from check_native_research import build
from export_research_bundle import export, verify
from run_brain_touch_mujoco import recovery_waves
from run_track_b import OUT
from oraclarva.research_baseline import baseline


def touch_inputs(p, axial):
    start = round(1000*p["touch_at"])
    return (start, start+round(1000*p["touch_s"]), p["touch_hz"],
            start+round(1000*axial["touch_duration_s"]), axial["touch_current_a"])


def protocol_fields(job, protocol, ctx):
    return [*touch_inputs(job[-1], protocol.parameters),
            protocol.index_by_id["environment_touch:anterior"], *ctx.groups["touch_II_III"]]


def recovery_projection(trace):
    """Diagnostic only. Use the pre-step tail-to-midpoint axis for each increment."""
    xy = trace[21999:37000, :39].reshape(-1, 13, 3)[:, :, :2]
    forward = xy[:-1, 6] - xy[:-1, -1]
    forward /= np.linalg.norm(forward, axis=1)[:, None]
    return float((np.diff(xy.mean(axis=1), axis=0) * forward).sum() * 1e6)


def measure(trace):
    if trace.shape != (40000, 46) or not np.isfinite(trace).all():
        raise ValueError("Need a complete 40 s touch trial")
    poses = trace[[11999, 21999, 36999], :39].reshape(3, 13, 3)[:, :, :2]
    poses = np.array([round(float(x)*1e6, 9) for x in poses.flat]).reshape(poses.shape)
    forward = poses[0, 0] - poses[0, 6]
    forward /= np.linalg.norm(forward)
    backup, resume = np.diff(poses.mean(axis=1), axis=0) @ forward
    times = {f"A{k+1}": (np.flatnonzero(trace[:, 39+k])*.001).tolist() for k in range(6)}
    return dict(backup_um=float(backup), resume_um=float(resume),
                recovery_projection_um=recovery_projection(trace),
                cycles=recovery_waves(times, 22., 37.), forward_times_s=times)


def main():
    from run_brain_odor_navigation import BrainContext, make_larva
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(6), default=list(range(6)))
    args = parser.parse_args()
    ref = baseline()
    p = ref["parameters"]
    ctx = BrainContext.load(ref["fit"], p["bg_hz"], p["bg_mv"], {"PDM-DN":p["pdm_input_gain"]})
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_touch")
        for seed in args.seeds:
            folder = args.root / f"seed{seed}"
            meta = verify(folder) if folder.exists() else export(folder, seed)
            assert meta["seed"] == seed
            i, job = next((i, job) for i, (name, job) in enumerate(jobs)
                          if name == "touch" and job[:2] == [seed, "head_touch"])
            original = json.loads((OUT/f"{i}.json").read_text())
            assert original["seed"] == seed and original["condition"] == "head_touch"
            protocol = make_larva(dict(p, seed=seed))[0].protocol
            fields = protocol_fields(job, protocol, ctx)
            raw = subprocess.check_output([exe, folder], input=" ".join(map(str, fields)).encode())
            row = measure(np.frombuffer(raw, dtype=np.float64).reshape(40000, 46))
            row["seed"] = seed
            match = (round(row["backup_um"], 1) == original["displacement_0_5s_um"] and
                     round(row["resume_um"], 1) == original["displacement_5_15s_um"])
            row["matches_saved_precision"] = match
            print(json.dumps(row), flush=True)
            if not match:
                raise ValueError("Native and Python displacements differ")


if __name__ == "__main__":
    main()
