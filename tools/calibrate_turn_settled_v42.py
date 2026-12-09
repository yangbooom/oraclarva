"""Step 42: turn re-calibration with the settled rear-axis measure (docs/L1_MUJOCO_BODY_V1.md).

Pre-registered 2026-12-09 before any run of this script. Brain-free, step-39
body (calibrate_neural_turn_v19.BODY), LIF hold at 2e-10 A, identity given by
--identity. One left cast spike (2 nA into cast:left) at 6.3 / 7.6 / 8.9 s;
75 s; readouts over 60-75 s (rear axis = nodes 9 -> 12, head axis = 0 -> 3).
Grid: shift {1, 2} x fraction {0.25, 0.5, 0.75}; no-hold control at 6.3 s.
T3' settled rear rotation >= 30 deg in all three phases; T5' |head - rear| <=
15 deg; T6 net >= 0.5 x control; T7 A27h:A1 waves within +-1 of control.
Pick: fraction closest to 0.5, then shift closest to the control's stride in
segments per wave (waves 4-5), then the larger minimum rotation.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASES = (6.3, 7.6, 8.9)
DURATION = 75.0


def _angle(v) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def run(job):
    hold, frac, shift, cast_s, identity, *extra = job
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    import calibrate_neural_turn_v19 as v19  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    argv = v19.BODY.split() + ["--turn-hold-model", "lif", "--neural-muscle-identity", identity] + (list(extra[0]) if extra else [])
    if hold:
        argv += ["--turn-hold-current-a", "2e-10", "--turn-hold-fraction", str(frac), "--turn-hold-shift", str(shift)]
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(argv)))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    circuit = larva.circuit
    step0 = circuit.step
    idx = circuit.index_by_id
    mj = larva.body.mujoco
    log = []
    cast_ms = int(round(cast_s * 1000))

    def step(sample, *a, **k):
        ms = int(round(sample.time_s * 1000))
        if ms == cast_ms:
            circuit.network.excitatory_current_a[idx["cast:left"]] += 2e-9
        out = step0(sample, *a, **k)
        if ms % 250 == 0:
            n = np.asarray(mj.node_positions_m())[:, :2] * 1e6
            log.append((sample.time_s, _angle(n[0] - n[3]), _angle(n[-4] - n[-1]), n.mean(0).tolist(),
                        int(larva.protocol.spike_counts.get("premotor:A27h:A1", 0))))
        return out

    circuit.step = step
    larva.run(PlanarLinearField(baseline=0.0), posterior_touch=True, anterior_touch=False, duration_s=DURATION, record_trajectory_interval_s=1.0)
    t = np.array([x[0] for x in log])
    head = np.array([_wrap(x[1] - log[0][1]) for x in log])
    rear = np.array([_wrap(x[2] - log[0][2]) for x in log])
    cent = np.array([x[3] for x in log])
    a1 = np.array([x[4] for x in log])
    late = t >= 60.0
    onsets = [float(t[i]) for i in range(1, len(a1)) if a1[i] > a1[i - 1]]
    strides = []
    for i in range(len(onsets) - 1):
        i0, i1 = int(np.searchsorted(t, onsets[i])), int(np.searchsorted(t, onsets[i + 1]))
        strides.append(float(np.linalg.norm(cent[i1] - cent[i0])))
    return {
        "hold": hold, "fraction": frac, "shift": shift, "cast_s": cast_s,
        "rear_settled_deg": round(float(np.mean(rear[late])), 1),
        "head_minus_rear_deg": round(float(np.mean(np.abs([_wrap(h - r) for h, r in zip(head[late], rear[late])]))), 1),
        "cast_peak_head_deg": round(float(head[(t >= cast_s) & (t <= cast_s + 3)].max()), 1),
        "net_um": round(float(np.linalg.norm(cent[-1] - cent[0])), 1),
        "a1_waves": int(a1[-1]),
        "strides_um": [round(s, 1) for s in strides],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--identity", choices=("v1", "v2"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--body-extra", default="", help="extra body flags appended to every run, one quoted string (step 45 re-score)")
    parser.add_argument("--cells", nargs="*", default=None, help="restrict the grid to fraction:shift cells, e.g. 0.5:1 0.5:2")
    args = parser.parse_args(argv)
    grid = [(f, s) for s in (1, 2) for f in (0.25, 0.5, 0.75)]
    if args.cells:
        grid = [tuple((float(c.split(":")[0]), int(c.split(":")[1]))) for c in args.cells]
    extra = tuple(args.body_extra.split())
    jobs = [(False, 0.0, 2, PHASES[0], args.identity, extra)] + [(True, f, s, p, args.identity, extra) for f, s in grid for p in PHASES]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, jobs))
    control, runs = results[0], results[1:]
    seg_um = 1290.0 / 12.0
    stride_seg = float(np.mean(control["strides_um"][3:5])) / seg_um
    cells = []
    for f, s in grid:
        rs = [r for r in runs if r["fraction"] == f and r["shift"] == s]
        t3 = all(r["rear_settled_deg"] >= 30.0 for r in rs)
        t5 = all(r["head_minus_rear_deg"] <= 15.0 for r in rs)
        t6 = all(r["net_um"] >= 0.5 * control["net_um"] for r in rs)
        t7 = all(abs(r["a1_waves"] - control["a1_waves"]) <= 1 for r in rs)
        cells.append({"fraction": f, "shift": s, "rotations": [r["rear_settled_deg"] for r in rs],
                      "min_rotation": min(r["rear_settled_deg"] for r in rs), "T3": t3, "T5": t5, "T6": t6, "T7": t7,
                      "eligible": t3 and t5 and t6 and t7})
    eligible = [c for c in cells if c["eligible"]]
    pick = None
    if eligible:
        pick = sorted(eligible, key=lambda c: (abs(c["fraction"] - 0.5), abs(c["shift"] - stride_seg), -c["min_rotation"]))[0]
    out = {"identity": args.identity, "control": control, "control_stride_segments_per_wave": round(stride_seg, 2),
           "cells": cells, "pick": pick, "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("control_stride_segments_per_wave", "cells", "pick")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
