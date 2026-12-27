#!/usr/bin/env python3
"""Head touch on the brain-driven steering body (MuJoCo or XPBD cast body).

The same brain loop as ``run_brain_chemotaxis.py`` (no odor). At ``--touch-at``
the head is touched for ``--touch-s``:
- brain route: Poisson input to the head-touch sensory set (class II/III,
  ``touch_II_III``), as in ``run_brain_body_crawl.py``;
- nerve-cord route: the body's anterior touch sensor
  (``environment_touch:anterior`` -> ``descending:MDN``; class III da neurons,
  Omamiuda-Ishikawa et al. 2020), pulse length from the axial config.

Conditions: spontaneous (no touch, false-positive control), head_touch, and
head_touch_mdn_lesion (axial MDN silenced and the brain MDN bridge removed).

Optional brain_touch_only and cord_touch_only leave both MDN relays intact
and stimulate one sensory route. They are excluded from the default protocol.

Readout from the body (not from the neural wave counters): displacement of the
centroid along the anatomical forward axis at touch time (mid -> head),
- backup: < -20 um over the 5 s after the touch;
- forward resumption: > +20 um in the 10 s after that window.
Windows are whole wave periods (about 5 s) because the MuJoCo centroid
oscillates within a cycle; ``--backup-window-s`` / ``--resume-window-s``
change them (default 5 / 10 s, step 15; touch_v5 uses 10 / 15 s). Also reported (diagnostic, not a criterion): the
maximum centroid speed over 0.5 s windows; > 500 um/s flags a slide (L1
crawling is ~90 um/s; step 21b defect). The -20/+20 um thresholds are those of
``run_brain_body_crawl.py``; the spontaneous condition gives the false-positive
rate of the same readout.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import run_brain_odor_navigation as nav  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.steering import PlanarLinearField  # noqa: E402

SAMPLE_S = 0.05
CONDITIONS = ("spontaneous", "head_touch", "head_touch_mdn_lesion")
ALL_CONDITIONS = CONDITIONS + ("brain_touch_only", "cord_touch_only")
_C: dict = {}


def _setup(fit_path, bg_hz, bg_mv, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    _C.update(ctx=ctx, steer=nav.steering_groups(ctx))


def recovery_waves(times, start, stop):
    """Use the crawl protocol's full A5-to-A5 cycles inside the recovery window."""
    from run_brain_crawl import interval_audit

    cycles, _ = interval_audit(times)
    return [(i, j) for i, j in cycles if start <= i and j <= stop]


def run_one(job):
    seed, condition, a = job
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"Unknown touch condition {condition!r}")
    ctx = _C["ctx"]
    brain_touch = condition not in ("spontaneous", "cord_touch_only")
    cord_touch = condition not in ("spontaneous", "brain_touch_only")
    lesion = condition == "head_touch_mdn_lesion"
    args = dict(a, touch_onset_s=a["touch_at"], lesion_axial=("descending:MDN",) if lesion else (), seed=seed)
    larva, bridges = nav.make_larva(args)
    if lesion:
        bridges = tuple(b for b in bridges if b != "descending:MDN")
    loop = nav.BrainLoop(ctx, seed, _C["steer"], a["orn_max_hz"], bridges, a.get("transducer_hz"), a.get("transducer_kw"))
    if brain_touch:
        idx = [int(i) for i in ctx.groups["touch_II_III"]]
        t0, t1, hz = a["touch_at"], a["touch_at"] + a["touch_s"], a["touch_hz"]
        loop.extra_rates = lambda t: {i: hz for i in idx} if t0 <= t < t1 else {}
    result = larva.run(
        PlanarLinearField(baseline=0.0),
        posterior_touch=False,
        anterior_touch=cord_touch,
        duration_s=a["duration_s"],
        record_trajectory_interval_s=SAMPLE_S,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    samples = result.trajectory_samples
    times = np.array([s["time_s"] for s in samples])
    nodes = [np.asarray(s["nodes_um"])[:, :2] for s in samples]
    mid = len(nodes[0]) // 2
    centers = np.array([n.mean(axis=0) for n in nodes])

    def at(t):
        return int(min(len(times) - 1, np.searchsorted(times, t)))

    i0 = at(a["touch_at"])
    fwd = nodes[i0][0] - nodes[i0][mid]
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    wb, wr = a.get("backup_window_s", 5.0), a.get("resume_window_s", 10.0)
    i1, i2 = at(a["touch_at"] + wb), at(a["touch_at"] + wb + wr)
    backup_um = float((centers[i1] - centers[i0]) @ fwd)
    resume_um = float((centers[i2] - centers[i1]) @ fwd)
    pre = at(a["touch_at"] - 5.0)
    # slide diagnostic (step 21b defect): max centroid speed over 0.5 s windows
    k = max(1, int(round(0.5 / SAMPLE_S)))
    speeds = np.linalg.norm(centers[k:] - centers[:-k], axis=1) / (times[k:] - times[:-k])
    diagnostic = {}
    if a.get("record_wave_times"):
        times_by_direction = larva.protocol.premotor_spike_times
        start = a["touch_at"] + wb
        diagnostic = dict(premotor_times_s=times_by_direction,
                          recovery_waves_s=recovery_waves(times_by_direction["forward"], start, start + wr))
    return {
        **diagnostic,
        "max_speed_0_5s_um_s": round(float(speeds.max()), 1) if speeds.size else 0.0,
        "seed": seed,
        "condition": condition,
        "readout_windows_s": [wb, wr],
        "backup_displacement_um": backup_um,
        "resume_displacement_um": resume_um,
        # Retain historical 5/10 s field names for existing readers.
        "pre_touch_forward_um_5s": round(float((centers[i0] - centers[pre]) @ fwd), 1),
        "displacement_0_5s_um": round(backup_um, 1),
        "displacement_5_15s_um": round(resume_um, 1),
        "backup": backup_um < -20.0,
        "forward_resumes": backup_um < -20.0 and resume_um > 20.0,
        "brain_mdn_spikes": int(loop.totals["MDN"]),
        "axial_mdn_spikes": int(result.axial_spike_counts.get("descending:MDN", 0)),
        "axial_counts": {k: int(v) for k, v in result.axial_spike_counts.items() if "A1" in k or k.startswith("descending:")},
    }


def summarize(rows):
    out = {}
    for c in ALL_CONDITIONS:
        rs = [r for r in rows if r["condition"] == c]
        if not rs:
            continue
        out[c] = {
            "n": len(rs),
            "backup_runs": int(sum(r["backup"] for r in rs)),
            "forward_resumes_runs": int(sum(r["forward_resumes"] for r in rs)),
            "displacement_0_5s_um_median": float(np.median([r["displacement_0_5s_um"] for r in rs])),
            "displacement_5_15s_um_median": float(np.median([r["displacement_5_15s_um"] for r in rs])),
            "pre_touch_forward_um_5s_median": float(np.median([r["pre_touch_forward_um_5s"] for r in rs])),
            "axial_mdn_spikes_mean": float(np.mean([r["axial_mdn_spikes"] for r in rs])),
            "runs_with_slide_over_500_um_s": int(sum(r.get("max_speed_0_5s_um_s", 0.0) > 500.0 for r in rs)),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=ALL_CONDITIONS)
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--touch-at", type=float, default=12.0)
    parser.add_argument("--touch-s", type=float, default=0.5)
    parser.add_argument("--backup-window-s", type=float, default=5.0)
    parser.add_argument("--resume-window-s", type=float, default=10.0)
    parser.add_argument("--touch-hz", type=float, default=150.0)
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=2e-10)
    parser.add_argument("--forward-current-a", type=float, default=2e-10)
    parser.add_argument("--mdn-current-a", type=float, default=1.5e-10)
    nav.add_body_args(parser)
    parser.set_defaults(cast_body=True)
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    keys = ("duration_s", "touch_at", "touch_s", "backup_window_s", "resume_window_s", "touch_hz", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a")
    params = {k: getattr(args, k) for k in keys}
    params.update(nav.body_params(args))
    jobs = [(s, c, params) for c in args.conditions for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=(args.fit, args.bg_hz, args.bg_mv, args.pdm_input_gain)) as pool:
        rows = nav.run_jobs(pool, run_one, jobs, args.out)
    report = {"fit": args.fit, "parameters": params, "summary": summarize(rows), "runs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
