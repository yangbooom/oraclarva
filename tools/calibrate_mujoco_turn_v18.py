"""L1 turn with thoracic waves: handoff rate and amplitude (docs/L1_MUJOCO_BODY_V1.md, step 29).

Pre-registered 2026-12-08 ~06:40, before any run of this script.

Step 28: with thoracic homolog muscles (T2, T3) in the cast and the wave,
body v1.3 turns 39-128 deg after a 77 deg cast; with the thorax out of the
wave, <= 26 deg. No setting was eligible, because T5 compared the run with
the head angle at the end of the cast. Luo et al. 2010 (L1) relate the run
to "the final orientation of the head at the end of the turning event".

Body and drive as step 28 with the thorax in the wave (W on; T3/T2 onsets
extrapolated from A1, A1 duty and time constants; derived).
Grid: handoff rate k {1.5, 2, 2.5} segments per cycle x amplitude a {0.25,
0.5, 0.75}.
Readouts: cast head angle; end-of-turn head angle (head-thorax axis, nodes
0-4, when the bend window passes A6, i.e. at t = cast + 8/k cycles); run
heading (centroid displacement over the 2 cycles after the turn ends,
relative to the start axis); stride over the whole crawl.
Crawl length: turn end + 2 cycles.
Targets: T3 run heading >= 30 deg; T5 |run heading - end-of-turn head angle|
<= 15 deg (Luo 2010); T6 stride >= 0.5 x 157 um.
Eligible: T3, T5, T6. Pick: k closest to 2 (Lahiri ~2 segments per wave),
then a closest to 0.5. None -> negative.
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
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1", "T3", "T2")
GREANEY = ROOT / "data/validation/greaney_2026_l1_kinematics_v0.json"
AXIAL = ROOT / "data/organism/l1_axial_locomotion_v1.json"
RATES = (1.5, 2.0, 2.5)
AMPS = (0.25, 0.5, 0.75)
WAVES = ("on",)
CAST_S = 2.0
ANT = ("T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6")
CAST_SEGS = ("T2", "T3", "A1", "A2")


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    (k_rate, amp, wave_t), mode = job
    s = 0.0
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {x: (g["segments"][x]["onset_phase_cycle_fraction"]["median"], g["segments"][x]["duty_cycle_percent"]["median"] / 100) for x in SEGS[:6]}
    step = float(np.mean([timing[SEGS[i + 1]][0] - timing[SEGS[i]][0] for i in range(5)]))
    timing["T3"] = ((timing["A1"][0] + step) % 1.0, timing["A1"][1])
    timing["T2"] = ((timing["A1"][0] + 2 * step) % 1.0, timing["A1"][1])
    hook_on, hook_off = (timing["A6"][0] + 0.25) % 1.0, timing["A1"][0]
    if mode == "backward":
        timing = {x: timing[y] for x, y in zip(SEGS, reversed(SEGS))}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = dict(p["muscle_activation_rise_tau_s_by_segment"]), dict(p["muscle_activation_decay_tau_s_by_segment"])
    for t_seg in ("T2", "T3"):  # thoracic homologs take A1's activation time constants
        rise[t_seg], decay[t_seg] = rise["A1"], decay["A1"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(
        drag_backward_n_s_per_m=1.0, drag_lateral_n_s_per_m=1.0, drag_forward_n_s_per_m=1.0,
        pitch_stiffness_scale=0.1, swing_traction_fraction=0.1, adhesion_n_per_node=1e-5, ground_stick_force_n=7e-6,
        mouth_hook_anchor_scale=max(1.0, s), mouth_hook_lateral_anchor_scale=s, thoracic_homolog_segments=("T2", "T3")))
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
    cast_head = 0.0
    cycles = (8.0 / k_rate + 2.0) if mode == "cast" else 4
    t_end = CAST_S + 8.0 / k_rate * period
    end_head = None
    total = t_wave0 + cycles * period
    contacts, zmax, cent = [], [], []
    for k in range(int(total / dt)):
        t = k * dt
        tw = t - t_wave0
        acts = {}
        for key, fibers in ids.items():
            seg, side = key
            if tw < 0.0:
                target = 1.0 if side == "left" and seg in CAST_SEGS else 0.0
            else:
                onset, duty = timing[seg]
                target = 1.0 if ((tw / period) % 1.0 - onset) % 1.0 < duty else 0.0
                if seg in ("T2", "T3") and wave_t == "off":
                    target = 0.0
                start = k_rate * tw / period
                if mode == "cast" and side == "left" and start <= ANT.index(seg) < start + 4.0:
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
        if mode == "cast" and end_head is None and t >= t_end:
            P = body.node_positions_m()[:, :2] * 1e6
            end_head = degrees(atan2(*(P[0] - P[4])[::-1])) - degrees(atan2(axis[1], axis[0]))
        if k % 100 == 0:
            cent.append((t, body.node_positions_m()[:, :2].mean(0) * 1e6))
    n = body.node_positions_m()[:, :2] * 1e6
    out = {"k": k_rate, "a": amp, "W": wave_t, "mode": mode, "contacts_median": float(np.median(contacts)),
           "lift_p95_um": round(float(np.percentile(zmax, 95)) - rest_zmax, 1)}
    if mode == "cast":
        c_from = next(c for t, c in cent if t >= t_end)
        d = n.mean(0) - c_from
        run = degrees(atan2(d[1], d[0])) - degrees(atan2(axis[1], axis[0]))
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {**out, "value": round((run + 180) % 360 - 180, 1), "midtail_deg": round((h1 - h0 + 180) % 360 - 180, 1),
                "run_um": round(float(np.linalg.norm(d)), 1), "cast_head_deg": round((cast_head + 180) % 360 - 180, 1),
                "end_head_deg": round((end_head + 180) % 360 - 180, 1),
                "stride_um": round(float((n.mean(0) - next(c for t, c in cent if t >= CAST_S)) @ axis) / cycles, 1)}
    return {**out, "value": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_turn_v18.json")
    args = parser.parse_args(argv)
    jobs = [((k, a, w), "cast") for w in WAVES for k in RATES for a in AMPS]
    jobs += [((2.0, 0.0, w), m) for w in WAVES for m in ("forward", "backward")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    straight = {(v["W"], v["mode"]): v["value"] for v in rows if v["mode"] != "cast"}
    for w in WAVES:
        print("thorax wave %s: straight forward %.1f backward %.1f um/cycle" % (w, straight[(w, "forward")], straight[(w, "backward")]))
    casts = [v for v in rows if v["mode"] == "cast"]
    for v in casts:
        v["T3"] = abs(v["value"]) >= 30.0
        v["T5"] = abs(v["value"] - v["end_head_deg"]) <= 15.0
        v["T6"] = v["stride_um"] >= 0.5 * 157.0
        v["eligible"] = v["T3"] and v["T5"] and v["T6"]
        print("W %-3s k %3.1f a %4.2f  cast head %6.1f  end head %6.1f  run heading %6.1f  mid-tail %6.1f  stride %6.1f  %s%s" % (
            v["W"], v["k"], v["a"], v["cast_head_deg"], v["end_head_deg"], v["value"], v["midtail_deg"], v["stride_um"],
            "".join(x for x in ("T3", "T5", "T6") if v[x]), "  ELIGIBLE" if v["eligible"] else ""))
    el = [v for v in casts if v["eligible"]]
    pick = sorted(el, key=lambda v: (abs(v["k"] - 2.0), abs(v["a"] - 0.5)))[0] if el else None
    print("pick", None if pick is None else (pick["W"], pick["k"], pick["a"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "straight": {"%s %s" % k: v for k, v in straight.items()}, "pick": pick}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
