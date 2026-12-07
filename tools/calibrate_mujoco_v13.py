"""Body v1.3: grounded body with a symmetric stick-slip ground law (docs/L1_MUJOCO_BODY_V1.md, step 23).

Pre-registered 2026-12-08 ~04:10, before any run of this script.

Literature (step 23 review): the only published larval model that crawls both
ways (Loveless et al. 2019) uses one roughly symmetric friction law; "if
friction is too strongly anisotropic, then locomotion can only occur in one
direction". Sun et al. 2022: stick-slip friction, asymmetry worth ~10% of
speed. Pehlevan et al. 2016: symmetric friction removed from contracting
(lifted) segments. Steps 7-22 used direction-dependent viscous drag and hit
exactly that trade-off. Stick force scale: Sun's friction/max-muscle-force
ratio (0.05/6.7 mN) x this body's 0.91 mN = 6.8 uN per node; Booth et al. 2023
measured 1-7 uN per protopodium (L2).
Pilots (not selections; stick coefficient 1 N s/m, adhesion 1e-5 N):
forward 147-166 um per cycle at F 2-7 uN; backward -99 to -158 um grounded
with no reverse dorsal lag, but -12 to -41 um with the body arched ~50 um
when the Heckscher reverse lag (0.35 s) is used.

Body: adhesion 1e-5 N within 20 um (step 22, fixed); ground stick
coefficient 1 N s/m (fixed: slip speed F/b <= 7 um/s, well below crawl
speeds). Pitch 0.1. No mouth hook.
Grid: stick force F {1, 2, 4, 7} uN x forward:backward ratio r {1, 1.5}
(mild asymmetry: L1 reverse is slower, Heckscher 2012) x swing traction f
{1, 0.1} x dorsal lag set {H: 0.05 s forward / 0.35 s reverse (Heckscher
2012), N: none}. Drive: Greaney L1 wave as steps 20-22, 4 cycles.
Targets: T1 forward in [140, 179.5] um; T2 backward with |reverse|/forward in
[0.7, 1.2]; T4 grounded (median contacts >= 8 and lift p95 <= 30 um, forward
and backward runs). T3 (held-bend turn) is reported, not a criterion: on the
grounded body the mid-tail heading cannot follow a head bend within 4 cycles
(step 22); turning is tested functionally by the oracle chemotaxis run.
Eligible: T1, T2, T4. Pick: forward closest to 153.2 um; ties (< 5 um) -> lag
set H, then r 1, then f 1, then F closest to 6.8 uN. None eligible ->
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
STICK_N = (1e-6, 2e-6, 4e-6, 7e-6)
RATIOS = (1.0, 1.5)
SWING = (1.0, 0.1)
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

    (fs, r, f, lagset), mode = job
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
        adhesion_n_per_node=ADHESION_N, ground_stick_force_n=fs))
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
    key = {"fs": fs, "r": r, "f": f, "lag": lagset, "mode": mode,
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
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_v13.json")
    args = parser.parse_args(argv)
    grid = [(fs, r, f, lg) for fs in STICK_N for r in RATIOS for f in SWING for lg in LAGS]
    jobs = [(c, mode) for c in grid for mode in ("forward", "backward", "turn")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(drive, jobs))
    table = {}
    for x in rows:
        c = (x["fs"], x["r"], x["f"], x["lag"])
        v = table.setdefault(c, {})
        v[x["mode"]] = x["value"]
        if x["mode"] in ("forward", "backward"):
            v[x["mode"][:4] + "_contacts"], v[x["mode"][:4] + "_lift_um"] = x["contacts_median"], x["lift_p95_um"]
    for c, v in table.items():
        fwd, b = v["forward"], v["backward"]
        v["reverse_ratio"] = round(-b / fwd, 2) if fwd > 0 else None
        v["T1"] = 140.0 <= fwd <= 179.5
        v["T2"] = b < 0 and fwd > 0 and 0.7 <= -b / fwd <= 1.2
        v["T4"] = min(v["forw_contacts"], v["back_contacts"]) >= 8 and max(v["forw_lift_um"], v["back_lift_um"]) <= 30.0
    eligible = [c for c, v in table.items() if v["T1"] and v["T2"] and v["T4"]]
    pick = None
    if eligible:
        best = min(abs(table[c]["forward"] - 153.2) for c in eligible)
        tied = [c for c in eligible if abs(table[c]["forward"] - 153.2) - best < 5.0]
        pick = sorted(tied, key=lambda c: (c[3] != "H", c[1] != 1.0, c[2] != 1.0, abs(c[0] - 6.8e-6)))[0]
    for c, v in sorted(table.items()):
        flag = "  ELIGIBLE" if c in eligible else ""
        print("F %4.1f uN r %3.1f f %3.1f lag %s  fwd %6.1f back %6.1f ratio %5s turn %6.1f  contacts %4.1f/%4.1f lift %5.1f/%5.1f  %s%s" % (
            c[0] * 1e6, c[1], c[2], c[3], v["forward"], v["backward"], v["reverse_ratio"], v["turn"], v["forw_contacts"], v["back_contacts"],
            v["forw_lift_um"], v["back_lift_um"], "".join(k for k in ("T1", "T2", "T4") if v[k]), flag))
    print("pick", pick)
    report = {"table": {"F=%g r=%g f=%g lag=%s" % c: v for c, v in table.items()},
              "eligible": [list(c) for c in eligible], "pick": list(pick) if pick else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
