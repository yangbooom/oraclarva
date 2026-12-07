"""Mouth-hook anchor + ground traction under L1 group timing (docs/L1_MUJOCO_BODY_V1.md, step 21).

Pre-registered 2026-12-08 ~02:40, before any run of this script. A pilot
(not a selection; m 1 r 1.25 and m 2 r 1.5 only, forward only) showed the
anchor lengthens the forward stride (104 -> 163 um at m 1 r 1.25, scale 10, W1).

Step 20: the ground drag ratio trades forward stride against backing up; no
setting met T1 and T2. Heckscher et al. 2012 (L1): external head muscles move
the mouth hooks forward "where they act as a point of anchorage"; the head
translocates in the piston phase and anchors while the wave runs. The body
gets a mouth-hook depressor channel (``mouth_hook_anchor_scale``: extra
backward drag on the head node while the channel is active). Only forward
waves drive it (in the brain-driven model: a derived A27h -> MHD coupling; the
snapshot's mouth-hook MN inputs are too sparse, step 21 check); backward waves
leave it off.

Grid: drag magnitude m {0.5, 1, 2} x ratio r {1, 1.25, 1.5} x anchor scale
{3, 10, 30} x window {W1: A5 onset -> A1 offset (hooks engaged while the wave
runs, released in the piston phase); W2: A6 onset + 25% stride -> A1 onset}.
Pitch 0.1. Drive: step-20 drive (Greaney L1 wave, rise k 0.5, 4 cycles; dorsal
delayed 0.05 s forward, 0.35 s reverse); the hook channel is on in its window
in forward and turn runs, off in backward runs.
Targets: T1 forward stride in [140, 179.5] um; T2 backward with |reverse| /
forward in [0.7, 1.2]; T3 held left A1-A3 bend turns >= 30 deg.
Eligible: T1, T2, T3. Pick: forward closest to 153.2 um; ties (< 5 um) ->
smaller scale, then W1, then m = 1, then larger r. Reported for the pick:
forward, backward, turn, and the head-node excursion. None eligible ->
negative.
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
RATIOS = (1.0, 1.25, 1.5)
SCALES = (3.0, 10.0, 30.0)
WINDOWS = ("W1", "W2")
DORSAL_LAG_S = {"forward": 0.05, "turn": 0.05, "backward": 0.35}


def windows(timing):
    a6, a5, a1 = timing["A6"][0], timing["A5"][0], timing["A1"]
    return {"W1": (a5, (a1[0] + a1[1]) % 1.0), "W2": ((a6 + 0.25) % 1.0, a1[0])}


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    (m, r, scale, win), mode = job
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
        pitch_stiffness_scale=0.1, mouth_hook_anchor_scale=scale))
    for _ in range(200):
        body.step(1e-3)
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
        if k % 50 == 0:
            head.append(float((body.node_positions_m()[0, :2] * 1e6 - n0[0]) @ axis))
    n = body.node_positions_m()[:, :2] * 1e6
    key = {"m": m, "r": r, "scale": scale, "win": win, "mode": mode}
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
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_mouth_hook.json")
    args = parser.parse_args(argv)
    grid = [(m, r, sc, w) for m in MAGNITUDES for r in RATIOS for sc in SCALES for w in WINDOWS]
    jobs = [(c, mode) for c in grid for mode in ("forward", "turn")]
    # the hook is off in backward runs, so backward depends on (m, r) only
    jobs += [((m, r, SCALES[0], WINDOWS[0]), "backward") for m in MAGNITUDES for r in RATIOS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    back = {(x["m"], x["r"]): x["value"] for x in rows if x["mode"] == "backward"}
    table = {}
    for x in rows:
        if x["mode"] == "backward":
            continue
        c = (x["m"], x["r"], x["scale"], x["win"])
        table.setdefault(c, {"backward": back[(x["m"], x["r"])]})[x["mode"]] = x["value"]
        if x["mode"] == "forward":
            table[c]["head_backslip_um"] = x["head_backslip_um"]
    for c, v in table.items():
        fwd, b = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-b / fwd, 2) if fwd > 0 else None
        v["T1"] = 140.0 <= fwd <= 179.5
        v["T2"] = b < 0 and fwd > 0 and 0.7 <= -b / fwd <= 1.2
        v["T3"] = abs(v["turn"]) >= 30.0
    eligible = [c for c, v in table.items() if v["T1"] and v["T2"] and v["T3"]]
    pick = None
    if eligible:
        best = min(abs(table[c]["forward"] - 153.2) for c in eligible)
        tied = [c for c in eligible if abs(table[c]["forward"] - 153.2) - best < 5.0]
        pick = sorted(tied, key=lambda c: (c[2], c[3] != "W1", c[0] != 1.0, -c[1]))[0]
    for c, v in sorted(table.items()):
        flag = "  ELIGIBLE" if c in eligible else ""
        print("m %3.1f r %4.2f scale %4.0f %s  fwd %6.1f  back %6.1f  ratio %5s  turn %6.1f  head-slip %5.1f%s" % (
            c[0], c[1], c[2], c[3], v["forward"], v["backward"], v["reverse_ratio"], v["turn"], v["head_backslip_um"], flag))
    print("pick", pick)
    report = {"table": {"m=%g r=%g scale=%g %s" % c: v for c, v in table.items()},
              "eligible": [list(c) for c in eligible], "pick": list(pick) if pick else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
