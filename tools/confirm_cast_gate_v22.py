"""Step 35d: confirm a step-35c pass on further unseen seeds (docs/L1_MUJOCO_BODY_V1.md).

Written 2026-12-08 while step 35c was running, before its result. Runs only
if a 35c cell passes; the cell (g, b) is passed on the command line. Same
assay, background and pass rule as calibrate_cast_gate_v21.py, on seeds 5-8
(gradient: 5-8 x 90, 270, 120 s; no odor: 5-8, 60 s). Pass: >= 0.70 of turns
improving with >= 30 turns, and mean no-odor rate in [2.4, 4.75] /min.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import calibrate_cast_gate_v20 as v20
import calibrate_cast_gate_v21 as v21

SEEDS = (5, 6, 7, 8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", type=float, required=True)
    parser.add_argument("--bias", type=float, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=v20.R / "mujoco_v1/confirm_cast_gate_v22.json")
    a = parser.parse_args(argv)
    jobs = [(a.gate, a.bias, s, x, 120.0) for s in SEEDS for x in (90.0, 270.0)]
    jobs += [(a.gate, a.bias, s, None, 60.0) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=v20._init) as pool:
        rows = list(pool.map(v21.run, jobs))
    grad = [r for r in rows if r["bearing"] is not None]
    none = [r for r in rows if r["bearing"] is None]
    n = sum(r["turns"] for r in grad)
    imp = sum(r["improving"] for r in grad)
    rate = float(np.mean([r["turns_per_min"] for r in none]))
    ch = np.abs([c for r in grad for c in r["heading_change_deg"]])
    ok = bool(n >= 30 and imp / n >= 0.70 and 2.4 <= rate <= 4.75)
    print("improving %d/%d  no-odor %.2f /min  NI %.3f  |turn| med %.1f  %s" % (
        imp, n, rate, float(np.mean([r["ni1s"] for r in grad])), float(np.median(ch)) if n else float("nan"),
        "PASS" if ok else "FAIL"))
    a.out.write_text(json.dumps({"gate": a.gate, "bias": a.bias, "pass": ok, "runs": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
