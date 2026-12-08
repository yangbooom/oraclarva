"""Step 35c: does sweep acceptance choose turn direction once the cast neurons can alternate? (docs/L1_MUJOCO_BODY_V1.md)

Pre-registered 2026-12-08, before any run of this script.

Step 35 (calibrate_cast_gate_v20.py) was negative, and its rows showed why the
b = 0 cells say nothing about acceptance: with identical drive and no noise
the two cast neurons fired in lockstep (equal spike counts in every run), so
there were no alternating sweeps to accept or reject. Fix: independent
Poisson background input to each cast neuron (tonic background drive, spec
section 2 allowed), fixed before this run at 200 Hz x 5e-11 A per event from a
20 s smoke test on seed 0 (no casts without gate; unequal left/right spikes
with gate 3.6e-11). 500 Hz cast without any gate and was rejected.

Assay as step 35 (oracle gate K 300, chemo_v14 body, fast ORN, LIF hold,
steering current 0), plus the background. Cells (gate g, steering-DN -> cast
bias b): (2.4e-11, 0), (3.6e-11, 0), (4.8e-11, 0), (2.4e-11, 3e-11).
Unseen seeds (step 35 used 0-1): gradient runs seeds 2-3 x bearings 90, 270,
120 s; no-odor runs seeds 2, 3, 4, 60 s.

Primary readout, per cell: fraction of turns improving bearing, pooled over
the 4 gradient runs. Cell passes if >= 0.70 with >= 20 turns AND mean no-odor
turn rate over 3 runs in [2.4, 4.75] /min. Four cells are tested: a single
pass at 0.70 / 20 turns (binomial p ~ 0.06 per cell) is weak and goes to a
confirmation on further unseen seeds before any adoption. Secondary (reported,
not judged): mean NI (1 s path), |heading change| median and p90 (L1 turns:
step 30b calibration 30 deg), head sweeps per turn, cast spikes per side.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import calibrate_cast_gate_v20 as v20

CELLS = ((2.4e-11, 0.0), (3.6e-11, 0.0), (4.8e-11, 0.0), (2.4e-11, 3e-11))
BACKGROUND_HZ = 200.0
BACKGROUND_A = 5e-11


def run(job):
    import run_brain_chemotaxis as rc  # noqa: PLC0415

    g, b, seed, bearing, duration = job
    p = v20._params(g, b)
    p["duration_s"] = duration
    p["cast_overrides"]["cast_generator"].update(background_hz=BACKGROUND_HZ, background_current_a=BACKGROUND_A)
    row = rc.run_one((seed, bearing, p))
    t = row["turns"]
    return {"g": g, "b": b, "seed": seed, "bearing": bearing, "duration_s": duration, "turns": len(t),
            "turns_per_min": len(t) / (duration / 60.0),
            "improving": sum(1 for x in t if x["bearing_improved"]),
            "heading_change_deg": [x["heading_change_deg"] for x in t],
            "head_sweeps": [x["head_sweeps"] for x in t],
            "ni1s": row["navigation_index_1s"], "cast_spikes": row["cast_spikes"], "path_1s_um": row["path_1s_um"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=v20.R / "mujoco_v1/calib_cast_gate_v21.json")
    args = parser.parse_args(argv)
    jobs = []
    for g, b in CELLS:
        jobs += [(g, b, s, x, 120.0) for s in (2, 3) for x in (90.0, 270.0)]
        jobs += [(g, b, s, None, 60.0) for s in (2, 3, 4)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=v20._init) as pool:
        rows = list(pool.map(run, jobs))
    table = {}
    for g, b in CELLS:
        rs = [r for r in rows if r["g"] == g and r["b"] == b]
        grad = [r for r in rs if r["bearing"] is not None]
        none = [r for r in rs if r["bearing"] is None]
        n = sum(r["turns"] for r in grad)
        imp = sum(r["improving"] for r in grad)
        ch = np.abs([c for r in grad for c in r["heading_change_deg"]])
        v = {"turns": n, "improving_frac": imp / n if n else None,
             "no_odor_turns_per_min": float(np.mean([r["turns_per_min"] for r in none])),
             "ni1s_mean": float(np.mean([r["ni1s"] for r in grad])),
             "abs_turn_median_deg": float(np.median(ch)) if n else None,
             "abs_turn_p90_deg": float(np.percentile(ch, 90)) if n else None}
        v["pass"] = bool(n >= 20 and v["improving_frac"] >= 0.70 and 2.4 <= v["no_odor_turns_per_min"] <= 4.75)
        table["g=%g b=%g" % (g, b)] = v
        print("g %.1e b %.0e  improving %s/%d  no-odor %.2f /min  NI %.3f  |turn| med %s p90 %s%s" % (
            g, b, imp, n, v["no_odor_turns_per_min"], v["ni1s_mean"],
            "%.1f" % v["abs_turn_median_deg"] if n else "-", "%.1f" % v["abs_turn_p90_deg"] if n else "-",
            "  PASS" if v["pass"] else ""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"table": table, "runs": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
