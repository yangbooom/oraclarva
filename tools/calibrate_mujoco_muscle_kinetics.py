"""Calibrate muscle activation rise kinetics and the denticle drag ratio of the
MuJoCo body on Greaney 2026 L1 calibration animals (docs/L1_MUJOCO_BODY_V1.md, step 7).

Pre-registered 2026-12-07, before any run of this script:

Drive: body only. Each segment A6-A1 is switched on and off with the Greaney
calibration median onset phase and duty cycle (period 5.044 s); the switch
passes through the axial circuit's first-order muscle activation (per-segment
rise tau x k, decay tau unchanged from ``l1_axial_locomotion_v1``). Four cycles;
metrics from cycles 3-4.

Shortening rate of a segment = 80% of its length drop / time from 10% to 90% of
the drop, within the window that starts at the segment's onset. (Greaney's
author field ``shortening_rate_um_s`` is not defined further; this is our
approximation of it.)

A. k in {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0} with the current drag ratio 2.2.
   Pick k minimising the mean over A6-A1 of |ln(model rate / calibration median)|.
B. With that k, drag ratio r in {2.2, 2.6, 3.0, 3.5, 4.0, 5.0}.
   Pick r minimising |stride - calibration median 153.2 um|.
Reported, not selected on: held-out shortening rates (not used before: an
independent check), held-out amplitude and contraction duration, and held-out
stride / speed (already viewed in steps 3-3b: not independent).
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
GREANEY = ROOT / "data/validation/greaney_2026_l1_kinematics_v0.json"
AXIAL = ROOT / "data/organism/l1_axial_locomotion_v1.json"


def simulate(job):
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    k, ratio, cycles, *rest = job
    extra = dict(rest[0]) if rest else {}
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {
        s: (g["segments"][s]["onset_phase_cycle_fraction"]["median"], g["segments"][s]["duty_cycle_percent"]["median"] / 100)
        for s in SEGS
    }
    p = json.loads(AXIAL.read_text())["parameters"]
    rise = p["muscle_activation_rise_tau_s_by_segment"]
    decay = p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(drag_forward_n_s_per_m=0.05 / ratio, **extra))
    for _ in range(100):
        body.step(1e-3)
    ids = {s: [f.fiber_id for f in body.fibers if not f.inert and f.fiber_id.startswith(s + ":")] for s in SEGS}
    # segment_lengths_m(): index 4..9 = A1..A6
    col = {s: 9 - i for i, s in enumerate(SEGS)}
    dt = 1e-3
    per = round(period / dt)
    a = dict.fromkeys(SEGS, 0.0)
    xs, lengths = [], []
    for step in range(cycles * per):
        phase = (step * dt / period) % 1.0
        acts = {}
        for s, (onset, duty) in timing.items():
            target = 1.0 if (phase - onset) % 1.0 < duty else 0.0
            tau = rise[s] * k if target > a[s] else decay[s]
            a[s] += (target - a[s]) * (1.0 - math.exp(-dt / tau))
            for fiber in ids[s]:
                acts[fiber] = a[s]
        body.set_fiber_activations(acts)
        body.step(dt)
        lengths.append(body.segment_lengths_m().copy())
        if step % per == per - 1:
            xs.append(body.node_positions_m().mean(0)[0])
    lengths = np.array(lengths)
    out = {"k": k, "ratio": ratio}
    out["stride_um"] = float(-(xs[-1] - xs[1]) / (len(xs) - 2) * 1e6)
    out["speed_um_s"] = out["stride_um"] / period
    seg_out = {}
    for s in SEGS:
        rates, amps, durs = [], [], []
        for c in range(2, cycles):
            start = round((c + timing[s][0]) * per)
            window = lengths[start : min(len(lengths), start + round(0.95 * per)), col[s]]
            if len(window) < per // 2:
                continue
            rest = window[0]
            low = window.min()
            drop = rest - low
            i_min = int(np.argmin(window))
            fall = window[: i_min + 1]
            t10 = int(np.argmax(fall <= rest - 0.1 * drop))
            t90 = int(np.argmax(fall <= rest - 0.9 * drop))
            rates.append(0.8 * drop / max(dt, (t90 - t10) * dt) * 1e6)
            amps.append(drop / rest * 100)
            durs.append(float((window < rest - 0.5 * drop).sum() * dt))
        seg_out[s] = {
            "shortening_rate_um_s": float(np.mean(rates)),
            "amplitude_percent": float(np.mean(amps)),
            "halfmax_duration_s": float(np.mean(durs)),
        }
    out["segments"] = seg_out
    return out


def rate_error(result, targets):
    return float(np.mean([
        abs(math.log(result["segments"][s]["shortening_rate_um_s"] / targets["segments"][s]["shortening_rate_um_s"]["median"]))
        for s in SEGS
    ]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_kinetics.json")
    args = parser.parse_args(argv)
    data = json.loads(GREANEY.read_text())
    cal, held = data["calibration_targets"], data["held_out_validation_targets"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        part_a = list(pool.map(simulate, [(k, 2.2, args.cycles) for k in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)]))
        for r in part_a:
            r["rate_error"] = rate_error(r, cal)
        k_pick = min(part_a, key=lambda r: r["rate_error"])["k"]
        part_b = list(pool.map(simulate, [(k_pick, ratio, args.cycles) for ratio in (2.2, 2.6, 3.0, 3.5, 4.0, 5.0)]))
    target = cal["cycle_metrics"]["stride_um"]["median"]
    pick = min(part_b, key=lambda r: abs(r["stride_um"] - target))
    held_rates = {s: (held["segments"][s]["shortening_rate_um_s"]["p10"], held["segments"][s]["shortening_rate_um_s"]["p90"]) for s in SEGS}
    report = {
        "part_a": part_a,
        "k_pick": k_pick,
        "part_b": part_b,
        "ratio_pick": pick["ratio"],
        "held_out": {
            "shortening_rate_inside_p10_p90": {
                s: [round(pick["segments"][s]["shortening_rate_um_s"], 1), held_rates[s], held_rates[s][0] <= pick["segments"][s]["shortening_rate_um_s"] <= held_rates[s][1]]
                for s in SEGS
            },
            "amplitude_inside_p10_p90": {
                s: [round(pick["segments"][s]["amplitude_percent"], 1), (held["segments"][s]["contraction_amplitude_percent"]["p10"], held["segments"][s]["contraction_amplitude_percent"]["p90"])]
                for s in SEGS
            },
            "contraction_duration_s": {
                s: [round(pick["segments"][s]["halfmax_duration_s"], 2), (held["segments"][s]["contraction_duration_s"]["p10"], held["segments"][s]["contraction_duration_s"]["p90"])]
                for s in SEGS
            },
            "stride_um_not_independent": [round(pick["stride_um"], 1), (held["cycle_metrics"]["stride_um"]["p10"], held["cycle_metrics"]["stride_um"]["p90"])],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for r in part_a:
        print("A k=%.1f err=%.3f rates %s stride %.1f" % (r["k"], r["rate_error"], [round(r["segments"][s]["shortening_rate_um_s"]) for s in SEGS], r["stride_um"]))
    for r in part_b:
        print("B r=%.1f stride %.1f speed %.1f" % (r["ratio"], r["stride_um"], r["speed_um_s"]))
    print(json.dumps(report["held_out"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
