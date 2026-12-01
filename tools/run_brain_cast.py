#!/usr/bin/env python3
"""Head casts of the brain-driven cast body.

The fitted L1EM brain drives the axial-steering body with the cast-body
parameters (``oraclarva.steering.cast_body_config``): the brain's steering DNs
feed the A1-A3 steering relays, its MDN and forward DNs feed the axial bridges,
and its two PDM-DNs gate the nerve-cord cast generator. No odor reaches the
body; the brain only receives ORN input from the field at each side of the head.

Conditions (one run per seed each):

- ``spontaneous``: no odor;
- ``pdm_activation``: Poisson input to the brain's PDM-DNs at ``--pdm-hz``
  during [``--pdm-at``, ``--pdm-at`` + ``--pdm-s``) (as for the stop test in
  ``run_brain_body_crawl.py``; Tastekin et al. 2018 report stops and turns);
- ``pdm_activation_cast_lesion``: the same with both cast neurons silenced;
- ``odor_drop``: uniform odor (field 0.5) that drops to 0 at ``--pdm-at``.

Head sweeps follow Gershow et al. 2012 (L2): a sweep starts when the body bend
exceeds 20 deg and ends when it falls below 10 deg or changes sign. Body bend is
the angle between head->midpoint and midpoint->tail. Outputs go to the
git-ignored data/local/.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import atan2, degrees
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import run_brain_odor_navigation as nav  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.steering import PlanarLinearField  # noqa: E402

LOCAL = ROOT / "data" / "local" / "l1em_public_connectome"
CONDITIONS = ("spontaneous", "pdm_activation", "pdm_activation_cast_lesion", "odor_drop")
SAMPLE_S = 0.05
_C: dict = {}


class StepField:
    """Uniform field at ``level`` until ``drop_at_s``, then 0."""

    def __init__(self, level: float, drop_at_s: float) -> None:
        self.level = level
        self.drop_at_s = drop_at_s

    def sample(self, position_m, time_s: float) -> float:
        del position_m
        return self.level if time_s < self.drop_at_s else 0.0

    def as_mapping(self):
        return {"type": "uniform_step", "level": self.level, "drop_at_s": self.drop_at_s}


def body_bend_deg(nodes_um) -> float:
    """Angle between head->midpoint and midpoint->tail (positive = left)."""
    n = np.asarray(nodes_um, dtype=float)[:, :2]
    mid = len(n) // 2
    head = n[0] - n[mid]
    tail = n[mid] - n[-1]
    angle = degrees(atan2(head[1], head[0]) - atan2(tail[1], tail[0]))
    return (angle + 180.0) % 360.0 - 180.0


def head_sweeps(bend_deg, start_deg: float = 20.0, end_deg: float = 10.0):
    """Gershow-style sweeps: list of (start index, end index, signed peak)."""
    sweeps = []
    start = None
    sign = 0.0
    peak = 0.0
    for i, b in enumerate(bend_deg):
        if start is None:
            if abs(b) > start_deg:
                start, sign, peak = i, float(np.sign(b)), b
            continue
        if abs(b) < end_deg or np.sign(b) != sign:
            sweeps.append((start, i, round(float(peak), 1)))
            start = None
            if abs(b) > start_deg:
                start, sign, peak = i, float(np.sign(b)), b
            continue
        if abs(b) > abs(peak):
            peak = b
    if start is not None:
        sweeps.append((start, len(bend_deg), round(float(peak), 1)))
    return sweeps


def window_metrics(bend, times, sweeps, lo, hi):
    times = np.asarray(times)
    bend = np.asarray(bend)
    mask = (times >= lo) & (times < hi)
    inside = [s for s in sweeps if lo <= times[s[0]] < hi]
    peaks = [abs(s[2]) for s in inside]
    signs = [np.sign(s[2]) for s in inside]
    return {
        "sweeps": len(inside),
        "sweeps_per_min": round(len(inside) / max(hi - lo, 1e-9) * 60.0, 1),
        "sweep_peak_deg_median": round(float(np.median(peaks)), 1) if peaks else None,
        "sweep_side_alternations": int(sum(a != b for a, b in zip(signs, signs[1:]))),
        "time_bend_over_20deg_frac": round(float(np.mean(np.abs(bend[mask]) > 20.0)), 3) if mask.any() else None,
    }


def _setup(fit_path, bg_hz, bg_mv, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    _C.update(ctx=ctx, steer=nav.steering_groups(ctx))


def run_one(job):
    seed, condition, a = job
    ctx = _C["ctx"]
    lesion = ("cast:left", "cast:right") if condition == "pdm_activation_cast_lesion" else ()
    larva, bridges = nav.make_larva(a, lesion)
    loop = nav.BrainLoop(ctx, seed, _C["steer"], a["orn_max_hz"], bridges, a.get("transducer_hz"), a.get("transducer_kw"))
    t0, t1 = a["pdm_at"], a["pdm_at"] + a["pdm_s"]
    if condition.startswith("pdm_activation"):
        pdm = {int(i): a["pdm_hz"] for i in ctx.groups["PDM-DN"]}
        loop.extra_rates = lambda t: pdm if t0 <= t < t1 else {}
    field = StepField(0.5, t0) if condition == "odor_drop" else PlanarLinearField(baseline=0.0)
    result = larva.run(
        field,
        posterior_touch=False,
        duration_s=a["duration_s"],
        record_trajectory_interval_s=SAMPLE_S,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    samples = result.trajectory_samples
    times = [s["time_s"] for s in samples]
    bend = [body_bend_deg(s["nodes_um"]) for s in samples]
    sweeps = head_sweeps(bend)
    counts = larva.circuit.spike_counts
    centers = np.array([np.mean(np.asarray(s["nodes_um"])[:, :2], axis=0) for s in samples])


    def net(lo, hi):
        idx = [i for i, t in enumerate(times) if lo <= t < hi]
        return round(float(np.linalg.norm(centers[idx[-1]] - centers[idx[0]])), 1) if len(idx) > 1 else 0.0

    def path(lo, hi):
        idx = [i for i, t in enumerate(times) if lo <= t < hi]
        return round(float(np.linalg.norm(np.diff(centers[idx], axis=0), axis=1).sum()), 1) if len(idx) > 1 else 0.0

    return {
        "seed": seed,
        "condition": condition,
        "before": window_metrics(bend, times, sweeps, max(0.0, t0 - a["pdm_s"]), t0),
        "during": window_metrics(bend, times, sweeps, t0, t1),
        "path_um_before": path(max(0.0, t0 - a["pdm_s"]), t0),
        "path_um_during": path(t0, t1),
        # Net centroid displacement: casting swings the body but goes nowhere.
        "net_um_before": net(max(0.0, t0 - a["pdm_s"]), t0),
        "net_um_during": net(t0, t1),
        "heading_change_deg": round(result.heading_change_deg, 1),
        "cast_spikes": {s: counts.get(f"cast:{s}", 0) for s in ("left", "right")},
        "pdm_dn_spikes": int(loop.totals.get("gate", 0)),
        "bend_deg_trace": [round(b, 1) for b in bend[:: max(1, round(0.25 / SAMPLE_S))]],
    }


def summarize(rows):
    out = {}
    for c in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == c]
        med = lambda key, w: float(np.median([r[w][key] or 0 for r in rs]))  # noqa: E731
        out[c] = {
            "n": len(rs),
            "sweeps_per_min_before_median": med("sweeps_per_min", "before"),
            "sweeps_per_min_during_median": med("sweeps_per_min", "during"),
            "sweep_peak_deg_during_median": med("sweep_peak_deg_median", "during"),
            "runs_more_sweeps_during": int(sum(r["during"]["sweeps"] > r["before"]["sweeps"] for r in rs)),
            "runs_alternating_during": int(sum(r["during"]["sweep_side_alternations"] >= 2 for r in rs)),
            "path_um_before_median": float(np.median([r["path_um_before"] for r in rs])),
            "path_um_during_median": float(np.median([r["path_um_during"] for r in rs])),
            "net_um_before_median": float(np.median([r["net_um_before"] for r in rs])),
            "net_um_during_median": float(np.median([r["net_um_during"] for r in rs])),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    nav.add_body_args(parser)
    parser.add_argument("--no-cast-body", dest="cast_body", action="store_false", help="use the v1 steering body (control)")
    parser.set_defaults(cast_body=True)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--pdm-at", type=float, default=8.0)
    parser.add_argument("--pdm-s", type=float, default=8.0)
    parser.add_argument("--pdm-hz", type=float, default=100.0)
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=4e-10)
    parser.add_argument("--forward-current-a", type=float, default=2e-10)
    parser.add_argument("--mdn-current-a", type=float, default=1.5e-10)
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0, help="scale every synapse onto the PDM-DNs (fitted excitability; 1 = fit as is)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    keys = ("duration_s", "pdm_at", "pdm_s", "pdm_hz", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a")
    params = {k: getattr(args, k) for k in keys}
    params.update(nav.body_params(args))
    jobs = [(s, c, params) for s in args.seeds for c in args.conditions]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=(args.fit, args.bg_hz, args.bg_mv, args.pdm_input_gain)) as pool:
        rows = list(pool.map(run_one, jobs))
    report = {"fit": args.fit, "pdm_input_gain": args.pdm_input_gain, "parameters": params, "summary": summarize(rows), "runs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
