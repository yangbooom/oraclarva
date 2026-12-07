"""Body capacity for an L1 turn: the cast bend is handed back along the body by the waves (docs/L1_MUJOCO_BODY_V1.md, step 27).

Pre-registered 2026-12-08 ~05:40, before any run of this script.

Steps 24-26: body v1.3 does not turn. The cast bend (+34 deg at the head)
is released when crawling resumes, and the body settles near the mean of
its bent shape (run heading 13-18 deg), whatever the friction law. The
literature (step 27 review) says the bend is not released.
- Lahiri et al. 2011 (PLoS One, L2 imaging, L1/L2 behaviour): head sweeps
  are "centered on the A1 segment"; for sweeps under 90 deg the bend
  "gradually propagates posteriorly, starting from the initial bend at
  T3-A3", about 2 more segments per wave, and after 3-4 waves "the entire
  larva has made its way around the bend".
- Berni 2015 (Curr Biol, L1): the asymmetry "is propagated posteriorly
  through a descending pathway as the movement progresses".
- Luo et al. 2010 (J Neurosci, L1): "the final orientation of the head at
  the end of the turning event corresponds to the direction of the
  subsequent run".
This step is body-only: can body v1.3 turn when driven by that motor
pattern? Making the brain produce it is a later step.

Body: v1.3, hook off. Cast as step 26: left A1-A3 held for 2 s with no wave.
Crawl: 4 forward Greaney cycles. A bend window of 3 segments starts at
A1-A3 and moves posteriorly at rate k segments per cycle. Left fibres in
the window get target max(wave, a); the window ends when it passes A6.
Grid: k {1, 2, 3} segments per cycle x a {0.5, 1.0}.
Readouts: cast head angle (head-thorax axis, nodes 0-4, at the end of the
cast); run heading (centroid displacement over the last 2 cycles, relative
to the start axis); forward stride over the crawl.
Targets: T3' run heading >= 30 deg; T5 |run heading - cast head angle| <=
15 deg (Luo 2010); T6 net forward displacement >= 0.5 x the step-23 stride
per cycle (a turn should not stop crawling).
Eligible: T3', T5, T6. Pick: k = 2 (Lahiri) if eligible, else the eligible
k closest to 2; then a = 1.0. None eligible -> negative.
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
RATES = (1.0, 2.0, 3.0)
AMPS = (0.5, 1.0)
CAST_S = 2.0
ANT = ("A1", "A2", "A3", "A4", "A5", "A6")


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    (k_rate, amp), mode = job
    s = 0.0
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {x: (g["segments"][x]["onset_phase_cycle_fraction"]["median"], g["segments"][x]["duty_cycle_percent"]["median"] / 100) for x in SEGS}
    hook_on, hook_off = (timing["A6"][0] + 0.25) % 1.0, timing["A1"][0]
    if mode == "backward":
        timing = {x: timing[y] for x, y in zip(SEGS, reversed(SEGS))}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = p["muscle_activation_rise_tau_s_by_segment"], p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(
        drag_backward_n_s_per_m=1.0, drag_lateral_n_s_per_m=1.0, drag_forward_n_s_per_m=1.0,
        pitch_stiffness_scale=0.1, swing_traction_fraction=0.1, adhesion_n_per_node=1e-5, ground_stick_force_n=7e-6,
        mouth_hook_anchor_scale=max(1.0, s), mouth_hook_lateral_anchor_scale=s))
    for _ in range(200):
        body.step(1e-3)
    rest_zmax = float(body.node_positions_m()[:, 2].max() * 1e6)
    n0 = body.node_positions_m()[:, :2] * 1e6
    axis = (n0[0] - n0[-1]) / np.linalg.norm(n0[0] - n0[-1])
    ids = {}
    for x in body.fibers:
        seg, side = x.fiber_id.split(":")[:2]
        if x.inert or seg not in SEGS:
            continue
        ids.setdefault((seg, side), []).append(x.fiber_id)
    a = dict.fromkeys(ids, 0.0)
    dt = 1e-3
    t_wave0 = CAST_S if mode == "cast" else 0.0
    cycles = 4
    total = t_wave0 + cycles * period
    contacts, zmax, cent = [], [], []
    for k in range(int(total / dt)):
        t = k * dt
        tw = t - t_wave0
        acts = {}
        for key, fibers in ids.items():
            seg, side = key
            if tw < 0.0:
                target = 1.0 if side == "left" and seg in ("A1", "A2", "A3") else 0.0
            else:
                onset, duty = timing[seg]
                target = 1.0 if ((tw / period) % 1.0 - onset) % 1.0 < duty else 0.0
                start = k_rate * tw / period
                if side == "left" and start <= ANT.index(seg) < start + 3.0:
                    target = max(target, amp)
            tau = rise[seg] * 0.5 if target > a[key] else decay[seg]
            a[key] += (target - a[key]) * (1 - math.exp(-dt / tau))
            for fiber in fibers:
                acts[fiber] = a[key]
        ph = (tw / period) % 1.0
        hook = mode != "backward" and tw >= 0.0 and (ph - hook_on) % 1.0 < (hook_off - hook_on) % 1.0
        acts[MOUTH_HOOK_CHANNEL] = 1.0 if hook else 0.0
        body.set_fiber_activations(acts)
        body.step(dt)
        if k % 20 == 0:
            contacts.append(int((body.normal_forces_n() > 1e-9).sum()))
            zmax.append(float(body.node_positions_m()[:, 2].max() * 1e6))
        if mode == "cast" and k == int(CAST_S / dt) - 1:
            P = body.node_positions_m()[:, :2] * 1e6
            cast_head = degrees(atan2(*(P[0] - P[4])[::-1])) - degrees(atan2(axis[1], axis[0]))
        if k % 100 == 0:
            cent.append((t, body.node_positions_m()[:, :2].mean(0) * 1e6))
    n = body.node_positions_m()[:, :2] * 1e6
    out = {"k": k_rate, "a": amp, "mode": mode, "contacts_median": float(np.median(contacts)),
           "lift_p95_um": round(float(np.percentile(zmax, 95)) - rest_zmax, 1)}
    if mode == "cast":
        c_from = next(c for t, c in cent if t >= total - 2 * period)
        d = n.mean(0) - c_from
        run = degrees(atan2(d[1], d[0])) - degrees(atan2(axis[1], axis[0]))
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {**out, "value": round((run + 180) % 360 - 180, 1), "midtail_deg": round((h1 - h0 + 180) % 360 - 180, 1),
                "run_um": round(float(np.linalg.norm(d)), 1), "cast_head_deg": round((cast_head + 180) % 360 - 180, 1),
                "stride_um": round(float((n.mean(0) - next(c for t, c in cent if t >= CAST_S)) @ axis) / cycles, 1)}
    return {**out, "value": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_turn_v16.json")
    args = parser.parse_args(argv)
    jobs = [((k, a), "cast") for k in RATES for a in AMPS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    for v in rows:
        v["T3"] = abs(v["value"]) >= 30.0
        v["T5"] = abs(v["value"] - v["cast_head_deg"]) <= 15.0
        v["T6"] = v["stride_um"] >= 0.5 * 157.0
        v["eligible"] = v["T3"] and v["T5"] and v["T6"]
        print("k %3.1f a %3.1f  cast head %6.1f  run heading %6.1f  mid-tail %6.1f  stride %6.1f  %s%s" % (
            v["k"], v["a"], v["cast_head_deg"], v["value"], v["midtail_deg"], v["stride_um"],
            "".join(x for x in ("T3", "T5", "T6") if v[x]), "  ELIGIBLE" if v["eligible"] else ""))
    el = [v for v in rows if v["eligible"]]
    pick = sorted(el, key=lambda v: (abs(v["k"] - 2.0), v["a"] != 1.0))[0] if el else None
    print("pick", None if pick is None else (pick["k"], pick["a"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "pick": pick}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
