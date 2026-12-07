"""Body v1.4: lateral vs axial stick force on body v1.3 (docs/L1_MUJOCO_BODY_V1.md, step 25).

Pre-registered 2026-12-08 ~05:20, before any run of this script.

Step 24: the oracle chemotaxis test on body v1.3 fails (mean NI -0.018;
bearing 0 -> +0.43, 180 -> -0.48: larvae keep their start heading). The
held-bend turn on v1.3 is ~+10 deg in 4 cycles. Step 23 made the ground
fore-aft symmetric (Loveless et al. 2019: needed to crawl both ways); it
also made lateral = axial stick, which nothing required. In the published
Loveless model code (github janeloveless/mechanics-of-exploration,
neuromech/model.py) friction magnitude depends on the velocity angle to
the body axis, so lateral and axial friction differ. The body follows the
head only if sideways slip costs more than sliding along the axis.

Body: v1.3 (adhesion 1e-5 N, stick coefficient 1 N s/m, axial stick 7 uN,
r 1, swing traction 0.1, no dorsal lag, no hook).
Grid: lateral stick scale s {1, 2, 4, 8, 16, 32} (lateral stick force = s x
7 uN). Drive and readouts as step 23 (4 Greaney cycles; turn = left A1-A3
held for 6 s while waves run, mid-tail heading change).
Targets: T1 forward in [140, 179.5] um; T2 |reverse|/forward in [0.7, 1.2];
T4 grounded (median contacts >= 8, lift p95 <= 30 um); T3 turn >= 30 deg.
Eligible: T1, T2, T3, T4. Pick: the smallest s that is eligible
(parsimony: closest to the symmetric law). None eligible -> negative.
If eligible: the oracle chemotaxis test (chemo_v13 assay, pass mean NI >
0.15) runs next on the pick.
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
STICK_N = (7e-6,)
RATIOS = (1.0,)
SWING = (0.1,)
LAT_SCALES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
LAGS = {"H": {"forward": 0.05, "turn": 0.05, "backward": 0.35}, "N": {"forward": 0.0, "turn": 0.0, "backward": 0.0}}
ADHESION_N = 1e-5
STICK_COEF = 1.0
DORSAL_LAG_S = {"forward": 0.05, "turn": 0.05, "backward": 0.35}


def windows(timing):
    a6, a5, a1 = timing["A6"][0], timing["A5"][0], timing["A1"]
    return {"W1": (a5, (a1[0] + a1[1]) % 1.0), "W2": ((a6 + 0.25) % 1.0, a1[0])}


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    ls, mode = job
    fs, r, f, lagset = 7e-6, 1.0, 0.1, "N"
    m, scale, win = STICK_COEF / 0.05, 1.0, "W2"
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
        adhesion_n_per_node=ADHESION_N, ground_stick_force_n=fs, ground_lateral_stick_scale=ls))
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
    lag = LAGS[lagset][mode]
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
    key = {"ls": ls, "mode": mode,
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
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_v14.json")
    args = parser.parse_args(argv)
    jobs = [(ls, mode) for ls in LAT_SCALES for mode in ("forward", "backward", "turn")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    table = {}
    for x in rows:
        v = table.setdefault(x["ls"], {})
        v[x["mode"]] = x["value"]
        v[x["mode"][:4] + "_contacts"], v[x["mode"][:4] + "_lift_um"] = x["contacts_median"], x["lift_p95_um"]
    for ls, v in table.items():
        fwd, b = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-b / fwd, 2) if fwd > 0 else None
        v["T1"] = 140.0 <= fwd <= 179.5
        v["T2"] = b < 0 and fwd > 0 and 0.7 <= -b / fwd <= 1.2
        v["T3"] = abs(v["turn"]) >= 30.0
        v["T4"] = min(v["forw_contacts"], v["back_contacts"]) >= 8 and max(v["forw_lift_um"], v["back_lift_um"]) <= 30.0
    eligible = sorted(ls for ls, v in table.items() if v["T1"] and v["T2"] and v["T3"] and v["T4"])
    pick = eligible[0] if eligible else None
    for ls, v in sorted(table.items()):
        print("lat x%4.0f  fwd %6.1f back %6.1f ratio %5s turn %6.1f  contacts %4.1f/%4.1f/%4.1f lift %5.1f/%5.1f  %s%s" % (
            ls, v["forward"], v["backward"], v["reverse_ratio"], v["turn"], v["forw_contacts"], v["back_contacts"], v["turn_contacts"],
            v["forw_lift_um"], v["back_lift_um"], "".join(k for k in ("T1", "T2", "T3", "T4") if v[k]), "  ELIGIBLE" if ls in eligible else ""))
    print("pick", pick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"table": {str(k): v for k, v in table.items()}, "eligible": eligible, "pick": pick}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
