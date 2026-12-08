"""Neural L1 turn: turn-hold register amplitude and handoff (docs/L1_MUJOCO_BODY_V1.md, step 30).

Pre-registered 2026-12-08, before any run of this script.

Step 29 (body-only drive): with the thorax in the wave and the cast bend
handed back ~2 segments per wave (Lahiri 2011), body v1.3 turns 42 deg and
the run follows the head (Luo 2010). Step 30 builds the same thing from
neurons: thoracic forward wave (derived A27h:A1 -> T3 -> T2 premotor chain),
the turn-hold register (cast spike sets T2-A2 gates on its side; each
forward-wave premotor spike copies the gates from `shift` segments anterior),
graded by recruiting a fraction of each hemisegment's MNs, and the
bilateral-min shortening sensor / tension gate (a bend does not open the
wave's sensor gates). Brain-free probe (not a selection): hold 3e-10 A,
fraction 0.5, shift 2 -> head 28 deg, mid-body 25.5 deg, +142 um in 24 s.

Run: body v1.3 (adhesion 1e-5 N, stick 7e-6 N, drag 1.0, swing fraction 0.1),
cast body, thoracic homolog T2 T3 with forward wave, axial
shortening_sensor_bilateral_min=1; no brain: posterior touch at 2 s starts
forward waves; a left cast spike is injected into the register at t = 0.
Duration 25 s (about 5 waves). Deterministic (no Poisson input), one run per
setting.
Grid: hold current {2e-10, 3e-10, 5e-10} A x recruitment fraction {0.25, 0.5,
0.75} x shift {1, 2} segments per wave.
Control (same body, no hold, no cast): forward displacement D0 and the
premotor:A27h:A1 spike count N0.
Readouts: head angle (nodes 0-4) at 15 s; run heading = direction of the
centroid displacement over 15-25 s (two cycles), relative to the start axis;
net displacement |c(25) - c(0)|; premotor:A27h:A1 spike count.
Targets: T3 run heading >= 30 deg towards the cast side; T5 |run heading -
head angle at 15 s| <= 15 deg (Luo 2010); T6 net displacement >= 0.5 x D0;
T7 A27h:A1 spikes within N0 +- 1 (the wave keeps its rhythm).
Eligible: T3, T5, T6, T7. Pick: shift 2 first (Lahiri ~2 segments per wave),
then fraction closest to 0.5, then the smallest current. Reported for the
pick (diagnostic, not a criterion): the right-cast mirror run.
None eligible -> negative.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURRENTS = (2e-10, 3e-10, 5e-10)
FRACTIONS = (0.25, 0.5, 0.75)
SHIFTS = (1, 2)
DURATION_S = 25.0
SAMPLE_S = 0.25
BODY = (
    "--body-engine mujoco --cast-body --thoracic-homolog T2 T3 --thoracic-forward-wave "
    "--axial-param shortening_sensor_bilateral_min=1 "
    "--mujoco-param adhesion_n_per_node=1e-5 --mujoco-param ground_stick_force_n=7e-6 "
    "--mujoco-param drag_backward_n_s_per_m=1.0 --mujoco-param drag_forward_n_s_per_m=1.0 "
    "--mujoco-param drag_lateral_n_s_per_m=1.0 --mujoco-param swing_traction_fraction=0.1"
)


def run(job):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tools"))
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    current, fraction, shift, side = job
    argv = BODY.split()
    if current > 0:
        argv += ["--turn-hold-current-a", str(current), "--turn-hold-fraction", str(fraction), "--turn-hold-shift", str(shift)]
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(argv)))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    if side is not None:
        register = larva.turn_hold
        original = register.motor_currents
        state = {"cast": False}

        def motor_currents():
            if not state["cast"]:
                register.cast_spike(side, 0.0, 1e-3)
                state["cast"] = True
            return original()

        register.motor_currents = motor_currents
    result = larva.run(PlanarLinearField(baseline=0.0), posterior_touch=True, anterior_touch=False,
                       duration_s=DURATION_S, record_trajectory_interval_s=SAMPLE_S)
    samples = result.trajectory_samples
    times = np.array([s["time_s"] for s in samples])
    nodes = [np.asarray(s["nodes_um"])[:, :2] for s in samples]
    centers = np.array([n.mean(axis=0) for n in nodes])
    axis = nodes[0][0] - nodes[0][-1]
    a0 = np.degrees(np.arctan2(axis[1], axis[0]))

    def rel(v):
        return float((np.degrees(np.arctan2(v[1], v[0])) - a0 + 180.0) % 360.0 - 180.0)

    def at(t):
        return int(min(len(times) - 1, np.searchsorted(times, t)))

    i15, i25 = at(15.0), at(25.0)
    return {
        "current": current, "fraction": fraction, "shift": shift, "side": side,
        "head_15s_deg": round(rel(nodes[i15][0] - nodes[i15][4]), 1),
        "run_heading_deg": round(rel(centers[i25] - centers[i15]), 1),
        "forward_um": round(float((centers[-1] - centers[0]) @ (axis / np.linalg.norm(axis))), 1),
        "net_um": round(float(np.linalg.norm(centers[-1] - centers[0])), 1),
        "a27h_a1_spikes": int(result.axial_spike_counts.get("premotor:A27h:A1", 0)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_neural_turn_v19.json")
    args = parser.parse_args(argv)
    grid = [(c, f, s, "left") for c in CURRENTS for f in FRACTIONS for s in SHIFTS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, [(0.0, 1.0, 2, None)] + grid))
    control, rows = rows[0], rows[1:]
    d0, n0 = control["forward_um"], control["a27h_a1_spikes"]
    for r in rows:
        r["T3"] = r["run_heading_deg"] >= 30.0
        r["T5"] = abs(r["run_heading_deg"] - r["head_15s_deg"]) <= 15.0
        r["T6"] = r["net_um"] >= 0.5 * d0
        r["T7"] = abs(r["a27h_a1_spikes"] - n0) <= 1
        r["eligible"] = r["T3"] and r["T5"] and r["T6"] and r["T7"]
        print("I %.0e f %.2f shift %d  head15 %6.1f  run %6.1f  net %6.1f  fwd %6.1f  A27h:A1 %d%s" % (
            r["current"], r["fraction"], r["shift"], r["head_15s_deg"], r["run_heading_deg"], r["net_um"],
            r["forward_um"], r["a27h_a1_spikes"], "  ELIGIBLE" if r["eligible"] else ""))
    print("control", control)
    eligible = [r for r in rows if r["eligible"]]
    pick = sorted(eligible, key=lambda r: (r["shift"] != 2, abs(r["fraction"] - 0.5), r["current"]))[0] if eligible else None
    mirror = run((pick["current"], pick["fraction"], pick["shift"], "right")) if pick else None
    print("pick", pick)
    print("mirror (right cast)", mirror)
    report = {"control": control, "rows": rows, "pick": pick, "mirror_right_cast": mirror}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
