"""Body v1.2: grounded body (film adhesion) + ground law + swing + mouth hook (docs/L1_MUJOCO_BODY_V1.md, step 22).

Pre-registered 2026-12-08 ~02:30, before any run of this script.

Defect found after step 21 (touch_v3): the body is held down by MuJoCo
adhesion only while a pad is in contact, so muscle torques arch it off the
substrate. Under the calibration drive the median number of nodes in contact
is 2 of 13 and the mid body rises 50-110 um above rest; in brain-driven runs
the body then slides on two points (> 1 mm/s for ~1 s; touch_v3 seed 104,
shuffle 1 "backs up" 9/10 at -342 um). Every traction calibration (steps
11-21) was done on this body. Fix: the water-film bridge keeps pulling a node
down while it is within 20 um of its rest height (``adhesion_n_per_node``
1e-5 N = the existing per-pad adhesion, ~ surface tension x wetted perimeter
1.4e-5 N; fixed, not fitted; capture 20 um fixed). Pilot at the step-21 pick:
median contacts 2 -> 10, but forward 142 -> 118, backward -101 -> -29, turn
-67 -> +7 deg, so the ground law is recalibrated on the grounded body.

Grid: drag magnitude m {0.5, 1, 2} x ratio r {1, 1.5, 2, 3.5} x swing
traction fraction f {1, 0.3, 0.1} (step 16; traction lost by shortening
segments, Booth et al. 2023) x mouth-hook anchor scale {1 (off), 3, 10}
(window W2, derived MHD drive, step 21). Pitch 0.1. Drive as step 21 (Greaney
L1 wave, dorsal delayed 0.05 s forward / 0.35 s reverse; hook off in
backward runs), 4 cycles.
Targets:
  T1 forward stride in [140, 179.5] um (Greaney L1 p10-p90);
  T2 backward with |reverse| / forward in [0.7, 1.2] (Heckscher 2012);
  T3 held left A1-A3 bend turns >= 30 deg;
  T4 grounded: median nodes in contact >= 8 of 13 and 95th percentile of
     the highest node <= rest + 30 um, in forward and backward runs.
Eligible: T1-T4. Pick: forward closest to 153.2 um; ties (< 5 um) -> hook off
first, then f = 1, then m = 1, then larger r. None eligible -> negative.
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
MAGNITUDES = (0.5, 1.0, 2.0)
RATIOS = (1.0, 1.5, 2.0, 3.5)
SWING = (1.0, 0.3, 0.1)
SCALES = (1.0, 3.0, 10.0)
ADHESION_N = 1e-5
DORSAL_LAG_S = {"forward": 0.05, "turn": 0.05, "backward": 0.35}


def windows(timing):
    a6, a5, a1 = timing["A6"][0], timing["A5"][0], timing["A1"]
    return {"W1": (a5, (a1[0] + a1[1]) % 1.0), "W2": ((a6 + 0.25) % 1.0, a1[0])}


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    (m, r, f, scale), mode = job
    win = "W2"
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {s: (g["segments"][s]["onset_phase_cycle_fraction"]["median"], g["segments"][s]["duty_cycle_percent"]["median"] / 100) for s in SEGS}
    hook_on, hook_off = windows(timing)[win]
    if mode == "backward":
        timing = {s: timing[x] for s, x in zip(SEGS, reversed(SEGS))}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = p["muscle_activation_rise_tau_s_by_segment"], p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(
        drag_backward_n_s_per_m=0.05 * m, drag_lateral_n_s_per_m=0.05 * m, drag_forward_n_s_per_m=0.05 * m / r,
        pitch_stiffness_scale=0.1, mouth_hook_anchor_scale=scale, swing_traction_fraction=f,
        adhesion_n_per_node=ADHESION_N))
    for _ in range(200):
        body.step(1e-3)
    rest_zmax = float(body.node_positions_m()[:, 2].max() * 1e6)
    contacts, zmax = [], []
    n0 = body.node_positions_m()[:, :2] * 1e6
    axis = (n0[0] - n0[-1]) / np.linalg.norm(n0[0] - n0[-1])
    ids = {}
    for x in body.fibers:
        seg, side = x.fiber_id.split(":")[:2]
        if x.inert or seg not in SEGS:
            continue
        ids.setdefault((seg, side, "D" if x.spatial_group in ("DL", "DO") else "V"), []).append(x.fiber_id)
    lag = DORSAL_LAG_S[mode]
    a = dict.fromkeys(ids, 0.0)
    dt, cycles = 1e-3, 4
    bend_until = 6.0 if mode == "turn" else -1.0
    head = []
    for k in range(int(cycles * period / dt)):
        t = k * dt
        acts = {}
        for key, fibers in ids.items():
            s, side, grp = key
            tt = t - (lag if grp == "D" else 0.0)
            onset, duty = timing[s]
            target = 1.0 if tt >= 0.0 and ((tt / period) % 1.0 - onset) % 1.0 < duty else 0.0
            if side == "left" and s in ("A1", "A2", "A3") and t < bend_until:
                target = 1.0
            tau = rise[s] * 0.5 if target > a[key] else decay[s]
            a[key] += (target - a[key]) * (1 - math.exp(-dt / tau))
            for fiber in fibers:
                acts[fiber] = a[key]
        ph = (t / period) % 1.0
        hook = mode != "backward" and (ph - hook_on) % 1.0 < (hook_off - hook_on) % 1.0
        acts[MOUTH_HOOK_CHANNEL] = 1.0 if hook else 0.0
        body.set_fiber_activations(acts)
        body.step(dt)
        if k % 20 == 0:
            contacts.append(int((body.normal_forces_n() > 1e-9).sum()))
            zmax.append(float(body.node_positions_m()[:, 2].max() * 1e6))
        if k % 50 == 0:
            head.append(float((body.node_positions_m()[0, :2] * 1e6 - n0[0]) @ axis))
    n = body.node_positions_m()[:, :2] * 1e6
    key = {"m": m, "r": r, "f": f, "scale": scale, "mode": mode,
           "contacts_median": float(np.median(contacts)), "lift_p95_um": round(float(np.percentile(zmax, 95)) - rest_zmax, 1)}
    if mode == "turn":
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {**key, "value": round((h1 - h0 + 180) % 360 - 180, 1)}
    steps = np.diff(head)
    return {**key, "value": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1),
            "head_backslip_um": round(float(-steps[steps < 0].sum()) / cycles, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_v12.json")
    args = parser.parse_args(argv)
    grid = [(m, r, f, sc) for m in MAGNITUDES for r in RATIOS for f in SWING for sc in SCALES]
    jobs = [(c, mode) for c in grid for mode in ("forward", "turn")]
    jobs += [((m, r, f, 1.0), "backward") for m in MAGNITUDES for r in RATIOS for f in SWING]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    back = {(x["m"], x["r"], x["f"]): x for x in rows if x["mode"] == "backward"}
    table = {}
    for x in rows:
        if x["mode"] == "backward":
            continue
        c = (x["m"], x["r"], x["f"], x["scale"])
        b = back[c[:3]]
        v = table.setdefault(c, {"backward": b["value"], "back_contacts": b["contacts_median"], "back_lift_um": b["lift_p95_um"]})
        v[x["mode"]] = x["value"]
        if x["mode"] == "forward":
            v["fwd_contacts"], v["fwd_lift_um"], v["head_backslip_um"] = x["contacts_median"], x["lift_p95_um"], x["head_backslip_um"]
    for c, v in table.items():
        fwd, b = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-b / fwd, 2) if fwd > 0 else None
        v["T1"] = 140.0 <= fwd <= 179.5
        v["T2"] = b < 0 and fwd > 0 and 0.7 <= -b / fwd <= 1.2
        v["T3"] = abs(v["turn"]) >= 30.0
        v["T4"] = min(v["fwd_contacts"], v["back_contacts"]) >= 8 and max(v["fwd_lift_um"], v["back_lift_um"]) <= 30.0
    eligible = [c for c, v in table.items() if v["T1"] and v["T2"] and v["T3"] and v["T4"]]
    pick = None
    if eligible:
        best = min(abs(table[c]["forward"] - 153.2) for c in eligible)
        tied = [c for c in eligible if abs(table[c]["forward"] - 153.2) - best < 5.0]
        pick = sorted(tied, key=lambda c: (c[3] != 1.0, c[2] != 1.0, c[0] != 1.0, -c[1]))[0]
    for c, v in sorted(table.items()):
        flag = "  ELIGIBLE" if c in eligible else ""
        print("m %3.1f r %3.1f f %3.1f hook %4.0f  fwd %6.1f back %6.1f ratio %5s turn %6.1f  contacts %4.1f/%4.1f lift %5.1f/%5.1f  %s%s" % (
            c[0], c[1], c[2], c[3], v["forward"], v["backward"], v["reverse_ratio"], v["turn"], v["fwd_contacts"], v["back_contacts"],
            v["fwd_lift_um"], v["back_lift_um"], "".join(k for k in ("T1", "T2", "T3", "T4") if v[k]), flag))
    print("pick", pick)
    report = {"table": {"m=%g r=%g f=%g hook=%g" % c: v for c, v in table.items()},
              "eligible": [list(c) for c in eligible], "pick": list(pick) if pick else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
