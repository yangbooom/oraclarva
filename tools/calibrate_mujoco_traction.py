"""Multi-target ground traction calibration of the MuJoCo body (docs/L1_MUJOCO_BODY_V1.md, step 17).

Pre-registered 2026-12-07 ~21:50, before any run of this script:

The ground law (viscous drag per node, gated by contact; forward:backward
ratio) was calibrated on one number, the forward stride (steps 7, 11b). It
turns a reversed (backward) L1 wave into forward motion (+108 um per cycle,
step 15), so the body cannot back up, and its turning depends on the same
law. Pitch stiffness inherited the step-11 yaw calibration without its own
target and sets how far contracting segments lift (step 16).

Free parameters (grid):
  drag magnitude m (x the current 0.05 N s/m backward and lateral drag) {1, 3, 10}
  forward:backward ratio r {1, 1.5, 2, 3.5}
  pitch stiffness scale {0.1 (current), 0.46 (derived wall model, step 1)}
Drive: step-7 L1 wave (Greaney calibration onset/duty, rise k 0.5), 4 cycles.
Targets:
  T1 forward stride -> Greaney L1 calibration median 153.2 um;
  T2 reversed wave moves the body backward with |reverse| / forward stride in
     [0.7, 1.2] (Heckscher et al. 2012, L1: reverse speed 0.70x forward,
     longer stride period);
  T3 reorientation: left A1-A3 bend held 5 s with the wave running turns the
     body by >= 30 deg (step 13 probe: -67 deg at the current law);
Eligible: T2 and T3. Pick: eligible with forward stride closest to 153.2 um;
ties (< 5 um) -> current pitch (0.1), then smaller m, then larger r.
Reported for the pick: A6-A1 shortening rates against the held-out bands
(step 7; not independent any more), one-sided A1-A3 bend capacity (step 11
target >= 57 deg). None eligible -> negative; the table is still reported.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from math import atan2, degrees
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
GREANEY = ROOT / "data/validation/greaney_2026_l1_kinematics_v0.json"
AXIAL = ROOT / "data/organism/l1_axial_locomotion_v1.json"
MAGNITUDES = (1.0, 3.0, 10.0)
RATIOS = (1.0, 1.5, 2.0, 3.5)
PITCH = (0.1, 0.46)


def body_kwargs(m, r, pitch):
    return {
        "drag_backward_n_s_per_m": 0.05 * m,
        "drag_forward_n_s_per_m": 0.05 * m / r,
        "drag_lateral_n_s_per_m": 0.05 * m,
        "pitch_stiffness_scale": pitch,
    }


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    (m, r, pitch), mode = job
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {s: (g["segments"][s]["onset_phase_cycle_fraction"]["median"], g["segments"][s]["duty_cycle_percent"]["median"] / 100) for s in SEGS}
    if mode == "backward":
        timing = {s: timing[x] for s, x in zip(SEGS, reversed(SEGS))}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = p["muscle_activation_rise_tau_s_by_segment"], p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(**body_kwargs(m, r, pitch)))
    for _ in range(200):
        body.step(1e-3)
    n0 = body.node_positions_m()[:, :2] * 1e6
    axis = (n0[0] - n0[-1]) / np.linalg.norm(n0[0] - n0[-1])
    ids = {(s, side): [x.fiber_id for x in body.fibers if not x.inert and x.fiber_id.startswith(f"{s}:{side}")] for s in SEGS for side in ("left", "right")}
    a = dict.fromkeys(ids, 0.0)
    dt, cycles = 1e-3, 4
    bend_until = 6.0 if mode == "turn" else -1.0
    for k in range(int(cycles * period / dt)):
        t = k * dt
        phase = (t / period) % 1.0
        acts = {}
        for (s, side), fibers in ids.items():
            onset, duty = timing[s]
            target = 1.0 if (phase - onset) % 1.0 < duty else 0.0
            if side == "left" and s in ("A1", "A2", "A3") and t < bend_until:
                target = 1.0
            tau = rise[s] * 0.5 if target > a[(s, side)] else decay[s]
            a[(s, side)] += (target - a[(s, side)]) * (1 - math.exp(-dt / tau))
            for fiber in fibers:
                acts[fiber] = a[(s, side)]
        body.set_fiber_activations(acts)
        body.step(dt)
    n = body.node_positions_m()[:, :2] * 1e6
    key = {"m": m, "r": r, "pitch": pitch, "mode": mode}
    if mode == "turn":
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {**key, "value": round((h1 - h0 + 180) % 360 - 180, 1)}
    return {**key, "value": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1)}


def pick_extras(cfg):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tools"))
    from calibrate_mujoco_muscle_kinetics import simulate  # noqa: PLC0415
    from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415
    from run_brain_cast import body_bend_deg  # noqa: PLC0415

    m, r, pitch = cfg
    kw = body_kwargs(m, r, pitch)
    # simulate() sets drag_forward = 0.05 / ratio, so ratio = r / m gives 0.05 m / r
    kin = simulate((0.5, r / m, 4, {k: v for k, v in kw.items() if k != "drag_forward_n_s_per_m"}))
    body = MujocoLarvaBody(params=MujocoBodyParameters(**kw))
    for _ in range(100):
        body.step(1e-3)
    ids = [f.fiber_id for f in body.fibers if not f.inert and f.side == "left" and f.fiber_id.split(":")[0] in ("A1", "A2", "A3")]
    body.set_fiber_activations({i: 1.0 for i in ids})
    for _ in range(2000):
        body.step(1e-3)
    held = json.loads(GREANEY.read_text())["held_out_validation_targets"]["segments"]
    rates = {s: round(kin["segments"][s]["shortening_rate_um_s"], 1) for s in SEGS}
    return {
        "rates": rates,
        "rates_inside_held_out": {s: held[s]["shortening_rate_um_s"]["p10"] <= rates[s] <= held[s]["shortening_rate_um_s"]["p90"] for s in SEGS},
        "a1_a3_bend_capacity_deg": round(abs(body_bend_deg((body.node_positions_m() * 1e6).tolist())), 1),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_traction.json")
    args = parser.parse_args(argv)
    grid = [(m, r, p) for m in MAGNITUDES for r in RATIOS for p in PITCH]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, [(cfg, mode) for cfg in grid for mode in ("forward", "backward", "turn")]))
    table = {}
    for row in rows:
        table.setdefault((row["m"], row["r"], row["pitch"]), {})[row["mode"]] = row["value"]
    for cfg, v in table.items():
        fwd, back = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-back / fwd, 2) if fwd > 0 else None
        v["T2"] = back < 0 and fwd > 0 and 0.7 <= -back / fwd <= 1.2
        v["T3"] = abs(v["turn"]) >= 30.0
    eligible = [c for c, v in table.items() if v["T2"] and v["T3"]]
    pick = None
    if eligible:
        best = min(abs(table[c]["forward"] - 153.2) for c in eligible)
        tied = [c for c in eligible if abs(table[c]["forward"] - 153.2) - best < 5.0]
        pick = sorted(tied, key=lambda c: (c[2] != 0.1, c[0], -c[1]))[0]
    for c, v in table.items():
        flag = "  ELIGIBLE" if c in eligible else ""
        print("m %4.1f r %3.1f pitch %.2f  fwd %6.1f  back %6.1f  ratio %5s  turn %6.1f%s" % (c + (v["forward"], v["backward"], v["reverse_ratio"], v["turn"], flag)))
    print("pick", pick)
    report = {"table": {"m=%g r=%g pitch=%g" % c: v for c, v in table.items()}, "eligible": [list(c) for c in eligible], "pick": list(pick) if pick else None}
    if pick:
        report["pick_extras"] = pick_extras(pick)
        print(json.dumps(report["pick_extras"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
