"""Step 41: type-Is motor neuron RP5 -> VL1 (identity v2) vs v1 (docs/L1_MUJOCO_BODY_V1.md).

Pre-registered 2026-12-09 before any run of this script. Brain-free crawl
(posterior touch at 2 s, 30 s, step-39 body = calibrate_neural_turn_v19.BODY
with the LIF hold model), hash seed pinned by the caller (PYTHONHASHSEED=0).
C1 steady stride (centroid advance between A4 onsets, waves 4-5) >= 1.3 x v1;
C2 period (median A4 onset interval) within Greaney 3.75-6.12 s;
C3 grounding: median contacts >= 8 and lift p95 <= 30 um (from 5 s on).
Reported: per-wave strides, segment contraction amplitude A6-A1 (waves 3-5).
C4 (touch, touch_v6 protocol) runs separately.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
COL = {s: 9 - i for i, s in enumerate(SEGS)}


def crawl(version: str) -> dict:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    import calibrate_neural_turn_v19 as v19  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    argv = v19.BODY.split() + ["--turn-hold-model", "lif", "--neural-muscle-identity", version]
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(argv)))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    body = larva.body
    mj = body.mujoco
    rows = {"t": [], "a4": [], "vl1": [], "cent": [], "lengths": [], "contacts": [], "zmax": []}
    rest_z = float(mj.node_positions_m()[:, 2].max())
    original = body.set_fiber_activations
    count = [0]

    def setter(acts):
        count[0] += 1
        if count[0] % 10 == 0:
            n = np.asarray(mj.node_positions_m())
            rows["t"].append(count[0] * 1e-3)
            rows["a4"].append(float(acts.get("A4:left:M13:VL2", 0.0)))
            rows["vl1"].append(float(acts.get("A3:left:M12:VL1", 0.0)))
            rows["cent"].append((n[:, :2].mean(0) * 1e6).tolist())
            rows["lengths"].append((mj.segment_lengths_m() * 1e6).tolist())
            rows["contacts"].append(int((mj.normal_forces_n() > 1e-9).sum()))
            rows["zmax"].append(float((n[:, 2].max() - rest_z) * 1e6))
        return original(acts)

    body.set_fiber_activations = setter
    larva.run(PlanarLinearField(baseline=0.0), posterior_touch=True, anterior_touch=False, duration_s=30.0, record_trajectory_interval_s=1.0)
    t = np.array(rows["t"])
    a4 = np.array(rows["a4"]) > 0.5
    onsets = t[1:][np.diff(a4.astype(int)) == 1]
    cent = np.array(rows["cent"])
    axis = cent[-1] - cent[0]
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    idx = [int(np.argmin(np.abs(t - o))) for o in onsets]
    strides = [float((cent[idx[i + 1]] - cent[idx[i]]) @ axis) for i in range(len(idx) - 1)]
    lengths = np.array(rows["lengths"])
    amps = {}
    for s in SEGS:
        vals = []
        for o in onsets[2:5]:
            i0 = int(np.argmin(np.abs(t - o)))
            win = lengths[i0 : i0 + 480, COL[s]]
            if len(win) > 200:
                vals.append(float((win[0] - win.min()) / win[0] * 100))
        amps[s] = round(float(np.mean(vals)), 1) if vals else None
    late = t >= 5.0
    return {
        "version": version,
        "a4_onsets_s": [round(float(o), 2) for o in onsets],
        "strides_um": [round(s, 1) for s in strides],
        "steady_stride_um": round(float(np.mean(strides[3:5])), 1) if len(strides) >= 5 else None,
        "period_s": round(float(np.median(np.diff(onsets))), 2) if len(onsets) > 1 else None,
        "contacts_median": float(np.median(np.array(rows["contacts"])[late])),
        "lift_p95_um": round(float(np.percentile(np.array(rows["zmax"])[late], 95)), 1),
        "vl1_peak": round(float(max(rows["vl1"])), 2),
        "amplitude_percent": amps,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(2) as pool:
        v1, v2 = pool.map(crawl, ["v1", "v2"])
    c1 = v2["steady_stride_um"] >= 1.3 * v1["steady_stride_um"]
    c2 = 3.75 <= v2["period_s"] <= 6.12
    c3 = v2["contacts_median"] >= 8 and v2["lift_p95_um"] <= 30.0
    out = {"v1": v1, "v2": v2, "C1_stride": c1, "C2_period": c2, "C3_grounding": c3}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
