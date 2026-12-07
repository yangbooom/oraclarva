"""Protopodium swing traction for the MuJoCo body (docs/L1_MUJOCO_BODY_V1.md, step 16).

Pre-registered 2026-12-07 ~21:40, before any run of this script:

Finding (step 15): head touch drives MDN -> A18b backward waves in every
segment, but the larva does not back up (1/10). Body only, the step-7 L1 wave
played in reverse order (A1 first) moves the calibrated body FORWARD 108 um
per cycle: velocity-direction drag (backward 3.5x forward) is a ratchet that
turns any length oscillation into forward motion. With isotropic drag the
reversed wave moves it backward (-38 um). Real larvae back up with the same
muscles; Booth et al. 2023 (eLife RP87746) show that each segment's
protopodium leaves the substrate while the segment shortens (swing) and is
planted while it extends (stance). So traction depends on which segments are
in contact, not only on the direction of motion.

Model: ``swing_traction_fraction`` f (traction at full swing, 1 = off), with
lift starting at 10% and complete at 30% shortening (amplitude at full drive
is ~50%).
Grid: f in {1 (current), 0.3, 0.1, 0.03} x drag ratio r in {1, 2, 3.5}.
Drive: step-7 L1 wave (Greaney calibration onset/duty, k 0.5), 4 cycles,
forward and reversed segment order.
Eligible: reversed wave moves the body backward by > 20 um per cycle.
Pick: eligible with forward stride closest to the calibration median 153.2 um;
tie (< 5 um) -> the larger f (smaller change), then the larger r.
Reported: forward speed, A6-A1 shortening rates against the held-out bands,
and the reorientation probe (left A1-A3 bend held 5 s with the wave running).
None eligible -> negative.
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
FRACTIONS = (1.0, 0.3, 0.1, 0.03)
RATIOS = (1.0, 2.0, 3.5)


def drive(job):
    """mode: forward / backward / turn. Returns displacement per cycle along
    the initial body axis (um), or the heading change for 'turn'."""
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415

    f, r, mode = job
    g = json.loads(GREANEY.read_text())["calibration_targets"]
    period = g["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {s: (g["segments"][s]["onset_phase_cycle_fraction"]["median"], g["segments"][s]["duty_cycle_percent"]["median"] / 100) for s in SEGS}
    if mode == "backward":
        timing = {s: timing[m] for s, m in zip(SEGS, reversed(SEGS))}
    p = json.loads(AXIAL.read_text())["parameters"]
    rise, decay = p["muscle_activation_rise_tau_s_by_segment"], p["muscle_activation_decay_tau_s_by_segment"]
    body = MujocoLarvaBody(params=MujocoBodyParameters(drag_forward_n_s_per_m=0.05 / r, swing_traction_fraction=f))
    for _ in range(200):
        body.step(1e-3)
    n0 = body.node_positions_m()[:, :2] * 1e6
    axis = (n0[0] - n0[-1]) / np.linalg.norm(n0[0] - n0[-1])
    ids = {(s, side): [x.fiber_id for x in body.fibers if not x.inert and x.fiber_id.startswith(f"{s}:{side}")] for s in SEGS for side in ("left", "right")}
    a = dict.fromkeys(ids, 0.0)
    dt, cycles = 1e-3, 4
    bend_until = 1.0 + 5.0 if mode == "turn" else -1.0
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
    if mode == "turn":
        h0 = degrees(atan2(*(n0[6] - n0[-1])[::-1]))
        h1 = degrees(atan2(*(n[6] - n[-1])[::-1]))
        return {"f": f, "r": r, "mode": mode, "heading_change_deg": round((h1 - h0 + 180) % 360 - 180, 1)}
    return {"f": f, "r": r, "mode": mode, "um_per_cycle": round(float((n.mean(0) - n0.mean(0)) @ axis) / cycles, 1)}


def rates(job):
    sys.path.insert(0, str(ROOT / "tools"))
    from calibrate_mujoco_muscle_kinetics import simulate  # noqa: PLC0415

    f, r = job
    out = simulate((0.5, r, 4, {"swing_traction_fraction": f}))
    return {"f": f, "r": r, "stride_um": round(out["stride_um"], 1), "rates": {s: round(out["segments"][s]["shortening_rate_um_s"], 1) for s in SEGS}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_swing.json")
    args = parser.parse_args(argv)
    grid = [(f, r) for f in FRACTIONS for r in RATIOS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        moves = list(pool.map(drive, [(f, r, m) for f, r in grid for m in ("forward", "backward")]))
    table = {}
    for row in moves:
        table.setdefault((row["f"], row["r"]), {})[row["mode"]] = row["um_per_cycle"]
    eligible = [k for k, v in table.items() if v["backward"] < -20.0]
    pick = None
    if eligible:
        best = min(abs(table[k]["forward"] - 153.2) for k in eligible)
        tied = [k for k in eligible if abs(table[k]["forward"] - 153.2) - best < 5.0]
        pick = max(tied)
    report = {"table": {f"f={k[0]} r={k[1]}": v for k, v in table.items()}, "eligible": [list(k) for k in eligible], "pick": list(pick) if pick else None}
    for k, v in table.items():
        print("f %.2f r %.1f forward %6.1f backward %6.1f um/cycle %s" % (k[0], k[1], v["forward"], v["backward"], "ELIG" if k in eligible else ""))
    print("pick", pick)
    if pick:
        with ProcessPoolExecutor(max_workers=2) as pool:
            rate_row, turn = pool.map(lambda_free_rates_turn, [("rates", pick), ("turn", pick)])
        held = json.loads(GREANEY.read_text())["held_out_validation_targets"]["segments"]
        rate_row["inside_held_out"] = {s: held[s]["shortening_rate_um_s"]["p10"] <= rate_row["rates"][s] <= held[s]["shortening_rate_um_s"]["p90"] for s in SEGS}
        report["pick_rates"] = rate_row
        report["pick_turn"] = turn
        print(json.dumps(rate_row), json.dumps(turn))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


def lambda_free_rates_turn(job):
    kind, (f, r) = job
    return rates((f, r)) if kind == "rates" else drive((f, r, "turn"))


if __name__ == "__main__":
    raise SystemExit(main())
