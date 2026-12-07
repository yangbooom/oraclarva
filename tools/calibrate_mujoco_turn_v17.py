"""Thoracic segments in the L1 turn, with the bend handed back (docs/L1_MUJOCO_BODY_V1.md, step 28).

Pre-registered 2026-12-08 ~06:00, before any run of this script.

Step 27: on body v1.3 (abdominal muscles A1-A6 only) a cast handed back
along the body turns at most 23 deg of a 35 deg cast. Berni 2015 (Curr
Biol, L1): "thoracic segments generate the asymmetric activity required for
turns", mainly T2-A2; Lahiri et al. 2011: sweeps are centred on A1 with the
bend at T3-A3. The body's optional thoracic homolog muscles (T2, T3 given
the A1 pattern; PR #59, derived) are switched on here.

Body: v1.3 + thoracic_homolog_segments (T2, T3); hook off.
Cast: left T2, T3, A1, A2 held for 2 s with no wave (Berni's T2-A2).
Crawl: 4 forward Greaney cycles. Wave timing for T3/T2 (factor W): "off" =
thorax not in the wave (bend only); "on" = onsets extrapolated from A1 by the
mean A2->A1 onset step, with A1's duty (derived, not measured). A 4-segment
bend window starts at T2-A2 and moves posteriorly at k segments per cycle;
left fibres in it get target max(wave, a). It ends when it passes A6.
Grid: W {off, on} x k {1, 2} x a {0.5, 1.0}.
Readouts and targets as step 27: T3' run heading >= 30 deg; T5 |run heading
- cast head angle| <= 15 deg; T6 stride >= 0.5 x 157 um. Also reported for
each W: straight forward and backward strides with the thorax on (no cast).
Eligible: T3', T5, T6. Pick: k = 2 (Lahiri) if eligible, else k = 1; then W
off (fewer derived parts); then a = 1.0. None -> negative.
Amendment (first launch crashed with KeyError 'T2' before any result): the
thoracic homologs take A1's muscle activation rise/decay time constants, as
they take A1's muscle pattern.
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
RATES = (1.0, 2.0)
AMPS = (0.5, 1.0)
WAVES = ("off", "on")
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
        if k % 100 == 0:
            cent.append((t, body.node_positions_m()[:, :2].mean(0) * 1e6))
    n = body.node_positions_m()[:, :2] * 1e6
    out = {"k": k_rate, "a": amp, "W": wave_t, "mode": mode, "contacts_median": float(np.median(contacts)),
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
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_turn_v17.json")
    args = parser.parse_args(argv)
    jobs = [((k, a, w), "cast") for w in WAVES for k in RATES for a in AMPS]
    jobs += [((1.0, 0.0, w), m) for w in WAVES for m in ("forward", "backward")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    straight = {(v["W"], v["mode"]): v["value"] for v in rows if v["mode"] != "cast"}
    for w in WAVES:
        print("thorax wave %s: straight forward %.1f backward %.1f um/cycle" % (w, straight[(w, "forward")], straight[(w, "backward")]))
    casts = [v for v in rows if v["mode"] == "cast"]
    for v in casts:
        v["T3"] = abs(v["value"]) >= 30.0
        v["T5"] = abs(v["value"] - v["cast_head_deg"]) <= 15.0
        v["T6"] = v["stride_um"] >= 0.5 * 157.0
        v["eligible"] = v["T3"] and v["T5"] and v["T6"]
        print("W %-3s k %3.1f a %3.1f  cast head %6.1f  run heading %6.1f  mid-tail %6.1f  stride %6.1f  %s%s" % (
            v["W"], v["k"], v["a"], v["cast_head_deg"], v["value"], v["midtail_deg"], v["stride_um"],
            "".join(x for x in ("T3", "T5", "T6") if v[x]), "  ELIGIBLE" if v["eligible"] else ""))
    el = [v for v in casts if v["eligible"]]
    pick = sorted(el, key=lambda v: (v["k"] != 2.0, v["W"] != "off", v["a"] != 1.0))[0] if el else None
    print("pick", None if pick is None else (pick["W"], pick["k"], pick["a"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "straight": {"%s %s" % k: v for k, v in straight.items()}, "pick": pick}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
