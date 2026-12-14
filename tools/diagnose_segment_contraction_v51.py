"""Step 51: which body change cut segment contraction from ~50% to ~35%?

Body only, brain-free. The step-7 test wave (Greaney calibration onsets and
duty, rise tau x MUSCLE_RISE_TAU_SCALE) drives A6-A1; the test signal is never
part of the model. Starting from the step-7 body, each later body parameter is
switched on alone, and from the current body each is switched off alone.

Amplitude per segment and cycle: (L_max - L_min) / L_max x 100 (step 2).
Also reported: L_max relative to the anatomical rest length, because a segment
that never re-extends has a small amplitude even if it contracts fully.
Metrics from the last three cycles. Outputs go to the git-ignored data/local/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
GREANEY = ROOT / "data/validation/greaney_2026_l1_kinematics_v0.json"
AXIAL = ROOT / "data/organism/l1_axial_locomotion_v1.json"

STEP7 = dict(drag_forward_n_s_per_m=0.05 / 3.5, drag_backward_n_s_per_m=0.05, drag_lateral_n_s_per_m=0.05,
             compression_relaxation=True)
CHANGES = {
    "drag": dict(drag_forward_n_s_per_m=1.0, drag_backward_n_s_per_m=1.0, drag_lateral_n_s_per_m=1.0, ground_stick_force_n=7e-6),
    "adhesion": dict(adhesion_n_per_node=1e-5),
    "swing": dict(swing_traction_fraction=0.1),
    "no_compression_relaxation": dict(compression_relaxation=False),
    "thorax": dict(thoracic_homolog_segments=("T2", "T3")),
}


def merged(names):
    out = dict(STEP7)
    for name in names:
        out.update(CHANGES[name])
    return out


def simulate(job):
    from oraclarva.mujoco_body import MUSCLE_RISE_TAU_SCALE, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    label, params, cycles = job
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {s: (g["segments"][s]["onset_phase_cycle_fraction"]["median"], g["segments"][s]["duty_cycle_percent"]["median"] / 100) for s in SEGS}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = p["muscle_activation_rise_tau_s_by_segment"], p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(**params))
    for _ in range(100):
        body.step(1e-3)
    ids = {s: [f.fiber_id for f in body.fibers if not f.inert and f.fiber_id.startswith(s + ":")] for s in SEGS}
    col = {s: 9 - i for i, s in enumerate(SEGS)}
    rest = {s: body.geometry[col[s]].rest_length_m for s in SEGS}
    dt, per = 1e-3, round(period / 1e-3)
    a = dict.fromkeys(SEGS, 0.0)
    lengths, xs = [], []
    for step in range(cycles * per):
        phase = (step * dt / period) % 1.0
        acts = {}
        for s, (onset, duty) in timing.items():
            target = 1.0 if (phase - onset) % 1.0 < duty else 0.0
            tau = rise[s] * MUSCLE_RISE_TAU_SCALE if target > a[s] else decay[s]
            a[s] += (target - a[s]) * (1.0 - math.exp(-dt / tau))
            for fiber in ids[s]:
                acts[fiber] = a[s]
        body.set_fiber_activations(acts)
        body.step(dt)
        lengths.append(body.segment_lengths_m())
        if step % per == per - 1:
            xs.append(body.node_positions_m()[:, 0].mean())
    lengths = np.array(lengths)
    amp, top, low = {}, {}, {}
    for s in SEGS:
        w = [lengths[c * per:(c + 1) * per, col[s]] for c in range(cycles - 3, cycles)]
        amp[s] = float(np.mean([(x.max() - x.min()) / x.max() * 100 for x in w]))
        top[s] = float(np.mean([x.max() for x in w]) / rest[s])
        low[s] = float(np.mean([x.min() for x in w]) / rest[s])
    return {"label": label, "parameters": params, "stride_um": float(-(xs[-1] - xs[-4]) / 3 * 1e6),
            "amplitude_percent": amp, "max_length_over_rest": top, "min_length_over_rest": low}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/contraction_v51.json")
    args = parser.parse_args(argv)
    names = tuple(CHANGES)
    jobs = [("step7", merged(()), args.cycles), ("current", merged(names), args.cycles)]
    jobs += [(f"step7+{n}", merged((n,)), args.cycles) for n in names]
    jobs += [(f"current-{n}", merged(x for x in names if x != n), args.cycles) for n in names]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(simulate, jobs):
            rows.append(r)
            print(f"{r['label']:36s} stride {r['stride_um']:6.1f}  amp", [round(r["amplitude_percent"][s]) for s in SEGS],
                  "max/rest", [round(r["max_length_over_rest"][s], 2) for s in SEGS],
                  "min/rest", [round(r["min_length_over_rest"][s], 2) for s in SEGS], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
