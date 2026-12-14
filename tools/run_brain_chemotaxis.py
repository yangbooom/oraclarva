#!/usr/bin/env python3
"""Run-and-turn chemotaxis of the brain-driven larva.

The fitted L1EM brain drives the steering body (default: the cast body) in a
linear odor gradient for ``--duration-s``. Only the appetitive ORNs at each side
of the head sense the field. The start heading is fixed, and the gradient is
rotated to set the initial bearing (0 = heading up the gradient).

Each run records the trajectory every ``SAMPLE_S`` and is segmented the way
larval tracking papers do it:

- head sweeps (Gershow et al. 2012, L2): body bend above 20 deg, ending below
  10 deg or on a sign change;
- a reorientation (turn) is a cluster of head sweeps whose gaps are shorter than
  ``--turn-gap-s``; runs are the stretches between turns;
- heading is the tail -> midpoint direction; bearing is its angle to the
  gradient (0 = up, 180 = down).

Per condition it reports turn rate by bearing (up vs down the gradient), run
duration, turn size, whether turns improve the bearing, head-sweep statistics
and the PDM-DN rate against the rate of odor change at the head. The values to
compare with are in ``docs/L1_RUN_TURN_CHEMOTAXIS_V0.md``. Outputs go to the
git-ignored data/local/.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import run_brain_odor_navigation as nav  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.steering import PlanarLinearField  # noqa: E402
from run_brain_cast import body_bend_deg, head_sweeps  # noqa: E402

SAMPLE_S = 0.05
START_HEADING_DEG = 180.0
_C: dict = {}


def _setup(fit_path, bg_hz, bg_mv, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    _C.update(ctx=ctx, steer=nav.steering_groups(ctx))


def wrap_deg(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def segment(times, bend, heading_deg, gradient_deg, turn_gap_s=2.0, settle_s=1.0):
    """Turns (clusters of head sweeps) and runs from a sampled trajectory.

    Returns a dict with the turns (start/end time, bearing before, heading
    change, whether |bearing| improved) and the run durations.
    """
    times = np.asarray(times, dtype=float)
    heading = np.asarray(heading_deg, dtype=float)
    bearing = wrap_deg(heading - gradient_deg)
    sweeps = head_sweeps(bend)
    clusters = []
    for s0, s1, peak in sweeps:
        t0, t1 = times[s0], times[min(s1, len(times) - 1)]
        if clusters and t0 - clusters[-1]["end_s"] < turn_gap_s:
            clusters[-1]["end_s"] = t1
            clusters[-1]["sweeps"].append(peak)
        else:
            clusters.append({"start_s": t0, "end_s": t1, "sweeps": [peak]})
    at = lambda t: float(np.interp(t, times, np.unwrap(np.radians(heading))))  # noqa: E731
    turns = []
    for c in clusters:
        before_t = c["start_s"] - settle_s
        after_t = c["end_s"] + settle_s
        if before_t < times[0] or after_t > times[-1]:
            continue
        h0, h1 = degrees(at(before_t)), degrees(at(after_t))
        b0 = float(wrap_deg(h0 - gradient_deg))
        b1 = float(wrap_deg(h1 - gradient_deg))
        turns.append(
            {
                "start_s": round(c["start_s"], 2),
                "end_s": round(c["end_s"], 2),
                "head_sweeps": len(c["sweeps"]),
                "bearing_before_deg": round(b0, 1),
                "heading_change_deg": round(float(wrap_deg(h1 - h0)), 1),
                "bearing_improved": bool(abs(b1) < abs(b0)),
            }
        )
    edges = [times[0]] + [x for c in clusters for x in (c["start_s"], c["end_s"])] + [times[-1]]
    runs = [round(b - a, 2) for a, b in zip(edges[::2], edges[1::2]) if b > a]
    return {"turns": turns, "runs_s": runs, "sweeps": [s[2] for s in sweeps], "bearing_deg": bearing}


def turn_rate_by_bearing(times, bearing, turns, half_width_deg=45.0):
    """Turns per minute that start while heading up (|b| < 45) or down (|b| > 135)."""
    dt = float(np.median(np.diff(times))) if len(times) > 1 else SAMPLE_S
    out = {}
    for name, test in (("up", lambda b: abs(b) < half_width_deg), ("down", lambda b: abs(b) > 180.0 - half_width_deg)):
        exposure_min = float(sum(test(b) for b in bearing)) * dt / 60.0
        n = sum(test(t["bearing_before_deg"]) for t in turns)
        out[name] = {"turns": int(n), "minutes": round(exposure_min, 3), "per_min": round(n / exposure_min, 2) if exposure_min > 0 else None}
    return out


def run_one(job):
    seed, bearing0, a = job
    ctx = _C["ctx"]
    larva, bridges = nav.make_larva({**a, "seed": seed})
    loop = nav.BrainLoop(ctx, seed, _C["steer"], a["orn_max_hz"], bridges, a.get("transducer_hz"), a.get("transducer_kw"))
    if bearing0 is None:
        gradient_deg, field = 0.0, PlanarLinearField(baseline=a["baseline"])
    else:
        # The body starts with its head at the origin and its tail on +x, so it
        # heads along -x (180 deg); rotating the gradient sets the bearing.
        gradient_deg = float(wrap_deg(START_HEADING_DEG - float(bearing0)))
        g = a["gradient"]
        field = PlanarLinearField(
            baseline=a["baseline"],
            gradient_x_per_m=g * cos(radians(gradient_deg)),
            gradient_y_per_m=g * sin(radians(gradient_deg)),
        )
    result = larva.run(
        field,
        posterior_touch=False,
        duration_s=a["duration_s"],
        record_trajectory_interval_s=SAMPLE_S,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    samples = result.trajectory_samples
    times = np.array([s["time_s"] for s in samples])
    nodes = [np.asarray(s["nodes_um"])[:, :2] for s in samples]
    mid = len(nodes[0]) // 2
    heading = np.array([degrees(atan2(*(n[mid] - n[-1])[::-1])) for n in nodes])
    bend = [body_bend_deg(s["nodes_um"]) for s in samples]
    seg = segment(times, bend, heading, gradient_deg, a["turn_gap_s"])
    centers = np.array([n.mean(axis=0) for n in nodes])
    up = np.array([cos(radians(gradient_deg)), sin(radians(gradient_deg))])
    head_conc = np.array([field.sample(_vec(n[0]), 0.0) for n in nodes])
    pdm = np.asarray(loop.pdm_per_ms, dtype=float)
    per_sample = round(SAMPLE_S * 1000)
    pdm_hz = np.array([pdm[i * per_sample : (i + 1) * per_sample].sum() for i in range(len(times))]) / SAMPLE_S / 2.0
    dcdt = np.gradient(head_conc, times)
    path = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
    # Path on the centroid sampled every 1 s: the 50 ms path also counts the
    # within-cycle centroid oscillation of the MuJoCo body (peristalsis, head
    # sweeps), about 3x the 1 s path. Larval tracking is usually smoothed at
    # this scale.
    step_1s = max(1, round(1.0 / SAMPLE_S))
    path_1s = float(np.linalg.norm(np.diff(centers[::step_1s], axis=0), axis=1).sum())
    up_disp = float((centers[-1] - centers[0]) @ up)
    falling, rising = dcdt < -1e-4, dcdt > 1e-4
    return {
        "seed": seed,
        "start_bearing_deg": bearing0,
        "duration_s": a["duration_s"],
        "turns": seg["turns"],
        "run_durations_s": seg["runs_s"],
        "head_sweep_peaks_deg": seg["sweeps"],
        "turn_rate_by_bearing": turn_rate_by_bearing(times, seg["bearing_deg"], seg["turns"]) if bearing0 is not None else None,
        "path_um": round(path, 1),
        "net_um": round(float(np.linalg.norm(centers[-1] - centers[0])), 1),
        "up_gradient_displacement_um": round(up_disp, 1) if bearing0 is not None else None,
        "navigation_index": round(up_disp / path, 3) if bearing0 is not None and path > 0 else None,
        "path_1s_um": round(path_1s, 1),
        "navigation_index_1s": round(up_disp / path_1s, 3) if bearing0 is not None and path_1s > 0 else None,
        # step 37 diagnostics: bearing series (mid->tail axis vs gradient),
        # late |bearing| (median, last 30 s), centroid track bearing over the
        # last 30 s, net unwrapped heading change, brain MDN spikes per 30 s.
        "bearing_every_5s_deg": [round(float(wrap_deg(heading[i] - gradient_deg)), 1) for i in range(0, len(times), max(1, round(5.0 / SAMPLE_S)))] if bearing0 is not None else None,
        "late_abs_bearing_deg": round(float(np.median(np.abs(wrap_deg(heading[times >= times[-1] - 30.0] - gradient_deg)))), 1) if bearing0 is not None else None,
        "late_track_bearing_deg": (lambda d: round(float(wrap_deg(degrees(atan2(d[1], d[0])) - gradient_deg)), 1))(centers[-1] - centers[int(np.searchsorted(times, times[-1] - 30.0))]) if bearing0 is not None else None,
        "net_heading_change_deg": round(float(np.degrees(np.unwrap(np.radians(heading)))[-1] - np.degrees(np.unwrap(np.radians(heading)))[0]), 1),
        "brain_mdn_per_30s": [int(sum(loop.mdn_per_ms[i:i + 30000])) for i in range(0, len(loop.mdn_per_ms), 30000)],
        "pdm_hz_mean": round(float(pdm_hz.mean()), 2),
        "bent_over_30deg_frac": round(float(np.mean(np.abs(bend) > 30.0)), 3),
        "pdm_hz_odor_falling": round(float(pdm_hz[falling].mean()), 2) if falling.any() else None,
        "pdm_hz_odor_rising": round(float(pdm_hz[rising].mean()), 2) if rising.any() else None,
        "cast_spikes": {s: int(larva.circuit.spike_counts.get(f"cast:{s}", 0)) for s in ("left", "right")},
        # Forward waves completed (A27h:A1 spikes) and GVLI / SEZ-DN1 activity.
        "forward_waves": int(result.axial_spike_counts.get("premotor:A27h:A1", 0)),
        # A27h spikes per segment: a mid-body count (A4) is reached only through
        # the posterior-to-anterior chain, not by anterior steering contractions.
        # Fraction of samples with mean segment activation > 0.5 (both sides
        # averaged), to compare with the Greaney L1 duty cycle.
        "duty_by_segment": {
            seg: round(float(np.mean([(x["segment_activation_left"][seg] + x["segment_activation_right"][seg]) / 2 > 0.5 for x in samples])), 3)
            for seg in ("A6", "A5", "A4", "A3", "A2", "A1")
        },
        "a27h_spikes": {s: int(result.axial_spike_counts.get(f"premotor:A27h:{s}", 0)) for s in ("A6", "A5", "A4", "A3", "A2", "A1")},
        "axial_counts": {k: int(v) for k, v in result.axial_spike_counts.items() if k.startswith(("inhibitory:GVLI", "descending:"))},
    }


def _vec(xy_um):
    from oraclarva.body3d import Vec3  # noqa: PLC0415

    return Vec3(float(xy_um[0]) * 1e-6, float(xy_um[1]) * 1e-6, 0.0)


def _nanmean(values):
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 2) if values else None


def summarize(rows):
    out = {}
    for key in sorted({str(r["start_bearing_deg"]) for r in rows}):
        rs = [r for r in rows if str(r["start_bearing_deg"]) == key]
        turns = [t for r in rs for t in r["turns"]]
        minutes = sum(r["duration_s"] for r in rs) / 60.0
        entry = {
            "n": len(rs),
            "turns_per_min": round(len(turns) / minutes, 2),
            "run_duration_s_median": round(float(np.median([d for r in rs for d in r["run_durations_s"]] or [0])), 2),
            "head_sweeps_per_turn_mean": round(float(np.mean([t["head_sweeps"] for t in turns])), 2) if turns else None,
            "abs_turn_angle_deg_median": round(float(np.median([abs(t["heading_change_deg"]) for t in turns])), 1) if turns else None,
            "head_sweep_abs_peak_deg_median": round(float(np.median([abs(p) for r in rs for p in r["head_sweep_peaks_deg"]] or [0])), 1),
            "pdm_hz_mean": round(float(np.mean([r["pdm_hz_mean"] for r in rs])), 2),
            "bent_over_30deg_frac_mean": round(float(np.mean([r["bent_over_30deg_frac"] for r in rs])), 3),
            "duty_by_segment_mean": {seg: round(float(np.mean([r["duty_by_segment"][seg] for r in rs])), 3) for seg in ("A6", "A5", "A4", "A3", "A2", "A1")},
            "a27h_a4_per_min": round(sum(r["a27h_spikes"]["A4"] for r in rs) / minutes, 2),
            "net_speed_um_s_median": float(np.median([r["net_um"] / r["duration_s"] for r in rs])),
            "path_um_median": float(np.median([r["path_um"] for r in rs])),
            "speed_1s_um_s_median": float(np.median([r.get("path_1s_um", np.nan) / r["duration_s"] for r in rs])),
        }
        if key != "None":
            up = [r["turn_rate_by_bearing"]["up"] for r in rs]
            down = [r["turn_rate_by_bearing"]["down"] for r in rs]
            rate = lambda xs: round(sum(x["turns"] for x in xs) / max(1e-9, sum(x["minutes"] for x in xs)), 2)  # noqa: E731
            entry.update(
                turn_rate_up_per_min=rate(up),
                turn_rate_down_per_min=rate(down),
                turns_improving_bearing_frac=round(float(np.mean([t["bearing_improved"] for t in turns])), 2) if turns else None,
                navigation_index_mean=round(float(np.mean([r["navigation_index"] for r in rs])), 3),
                navigation_index_1s_mean=round(float(np.mean([r.get("navigation_index_1s", np.nan) for r in rs])), 3),
                up_gradient_um_median=float(np.median([r["up_gradient_displacement_um"] for r in rs])),
                pdm_hz_falling_vs_rising=[
                    _nanmean([r["pdm_hz_odor_falling"] for r in rs]),
                    _nanmean([r["pdm_hz_odor_rising"] for r in rs]),
                ],
            )
        out[key] = entry
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--bearings", nargs="+", default=["0", "90", "180", "270"], help="start bearings in deg; 'none' = uniform field")
    parser.add_argument("--duration-s", type=float, default=120.0)
    parser.add_argument("--gradient", type=float, default=500.0, help="field change per metre")
    parser.add_argument("--baseline", type=float, default=0.5)
    parser.add_argument("--turn-gap-s", type=float, default=2.0)
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=4e-10)
    parser.add_argument("--forward-current-a", type=float, default=2e-10)
    parser.add_argument("--mdn-current-a", type=float, default=1.5e-10)
    nav.add_body_args(parser)
    parser.set_defaults(cast_body=True)
    parser.add_argument("--no-cast-body", dest="cast_body", action="store_false")
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0, help="scale every synapse onto the PDM-DNs (fitted excitability; 1 = fit as is)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    keys = ("duration_s", "gradient", "baseline", "turn_gap_s", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a")
    params = {k: getattr(args, k) for k in keys}
    params.update(nav.body_params(args))
    bearings = [None if b.lower() == "none" else float(b) for b in args.bearings]
    jobs = [(s, b, params) for b in bearings for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=(args.fit, args.bg_hz, args.bg_mv, args.pdm_input_gain)) as pool:
        rows = nav.run_jobs(pool, run_one, jobs, args.out)
    report = {"fit": args.fit, "pdm_input_gain": args.pdm_input_gain, "parameters": params, "summary": summarize(rows), "runs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
