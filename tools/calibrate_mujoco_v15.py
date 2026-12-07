"""Body v1.5: mouth hooks anchor the head in all directions; cast-then-crawl turn (docs/L1_MUJOCO_BODY_V1.md, step 26).

Pre-registered 2026-12-08 ~05:55, before any run of this script.

Steps 24-25: body v1.3 does not reorient (oracle chemotaxis NI -0.018; held-
bend turn ~10 deg), and lateral friction strength (cap x1-32, coefficient
x1-100) does not change that. Trace (exploratory): during a held left bend
the head swings ~35 deg and the tail counter-rotates ~15 deg; on release the
bend relaxes back about the middle, because the head node has no lateral
friction (free_lateral_head_nodes 2) and every node is in stance. With
symmetric friction, a chain changes heading only if the friction
distribution differs between bending and unbending. L1 sequence (Lahiri et
al. 2011; Heckscher et al. 2012, L1): the head sweeps while peristalsis is
paused, then crawling resumes in the new direction with the mouth hooks as
"a point of anchorage". Here the mouth-hook channel also resists sideways
slip of the head node (mouth_hook_lateral_anchor_scale).

Body: v1.3 (step 23 pick). Mouth-hook channel window W2 (step 21: A6 onset +
25% stride -> A1 onset) in forward and cast-turn runs; off in backward runs.
Grid: hook scale s {0 (off), 3, 10, 30, 100}: mouth_hook_anchor_scale =
max(1, s) (axial, backward slip) and mouth_hook_lateral_anchor_scale = s.
Runs: forward and backward (4 Greaney cycles, as step 23); cast-turn: left
A1-A3 held for 2 s with no wave and the hook off, then released and 3
forward Greaney cycles with the hook in its window.
Readout: T3' = direction of the centroid displacement over the last 2
cycles of the cast-turn run relative to the start axis (run heading after
the turn; Lahiri 2011, Gershow 2012). Also reported: mid-tail axis change.
Targets: T1 forward in [140, 179.5] um; T2 |reverse|/forward in [0.7, 1.2];
T4 grounded (median contacts >= 8, lift p95 <= 30 um, forward and backward);
T3' |run heading change| >= 30 deg.
Eligible: all four. Pick: the smallest eligible s. None -> negative. If
eligible, the oracle chemotaxis test (chemo_v13 assay, NI > 0.15) runs next
with the brain's A27h -> MHD drive on.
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
SCALES = (0.0, 3.0, 10.0, 30.0, 100.0)
CAST_S = 2.0


def drive(job):
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MOUTH_HOOK_CHANNEL, MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    s, mode = job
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
    cycles = 3 if mode == "cast" else 4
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
        if k % 100 == 0:
            cent.append((t, body.node_positions_m()[:, :2].mean(0) * 1e6))
    n = body.node_positions_m()[:, :2] * 1e6
    out = {"s": s, "mode": mode, "contacts_median": float(np.median(contacts)),
           "lift_p95_um": round(float(np.percentile(zmax, 95)) - rest_zmax, 1)}
    if mode == "cast":
        c_from = next(c for t, c in cent if t >= total - 2 * period)
        d = n.mean(0) - c_from
        run = degrees(atan2(d[1], d[0])) - degrees(atan2(axis[1], axis[0]))
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {**out, "value": round((run + 180) % 360 - 180, 1), "midtail_deg": round((h1 - h0 + 180) % 360 - 180, 1),
                "run_um": round(float(np.linalg.norm(d)), 1)}
    return {**out, "value": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_v15.json")
    args = parser.parse_args(argv)
    jobs = [(s, mode) for s in SCALES for mode in ("forward", "backward", "cast")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    table = {}
    for x in rows:
        v = table.setdefault(x["s"], {})
        v[x["mode"]] = x["value"]
        v[x["mode"] + "_contacts"], v[x["mode"] + "_lift_um"] = x["contacts_median"], x["lift_p95_um"]
        if x["mode"] == "cast":
            v["midtail_deg"], v["cast_run_um"] = x["midtail_deg"], x["run_um"]
    for s, v in table.items():
        fwd, b = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-b / fwd, 2) if fwd > 0 else None
        v["T1"] = 140.0 <= fwd <= 179.5
        v["T2"] = b < 0 and fwd > 0 and 0.7 <= -b / fwd <= 1.2
        v["T3"] = abs(v["cast"]) >= 30.0
        v["T4"] = min(v["forward_contacts"], v["backward_contacts"]) >= 8 and max(v["forward_lift_um"], v["backward_lift_um"]) <= 30.0
    eligible = sorted(s for s, v in table.items() if v["T1"] and v["T2"] and v["T3"] and v["T4"])
    pick = eligible[0] if eligible else None
    for s, v in sorted(table.items()):
        print("hook %5.0f  fwd %6.1f back %6.1f ratio %5s  cast-turn run %6.1f deg (mid-tail %6.1f, run %5.1f um)  contacts %4.1f/%4.1f lift %5.1f/%5.1f  %s%s" % (
            s, v["forward"], v["backward"], v["reverse_ratio"], v["cast"], v["midtail_deg"], v["cast_run_um"], v["forward_contacts"], v["backward_contacts"],
            v["forward_lift_um"], v["backward_lift_um"], "".join(k for k in ("T1", "T2", "T3", "T4") if v[k]), "  ELIGIBLE" if s in eligible else ""))
    print("pick", pick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"table": {str(k): v for k, v in table.items()}, "eligible": eligible, "pick": pick}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
