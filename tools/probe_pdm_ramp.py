#!/usr/bin/env python3
"""PDM-DN response to slow odor ramps, as met in a gradient (brain only).

Per seed: ORNs (both sides) through ``OrnTransducer``; spontaneous only for
0-2 s, concentration ``--c0`` from 2 s (adaptation), then from 6 s a ramp at
``--rate`` per second, falling in one run and rising in the other, for
``--ramp-s`` seconds. Readout: PDM-DN rate during the ramp, falling minus
rising (the signal a run-and-turn strategy needs), and the PDM-DN rate at
rest and while adapted to c0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from oraclarva.brain_body import BrainContext, OrnTransducer  # noqa: E402

_C: dict = {}


def _setup(fit_path, gains, bg):
    ctx = BrainContext.load(fit_path, 100.0, 6.0, gains)
    if bg:
        ctx.background_hz = ctx.background_hz.copy()
        for pattern, hz in bg:
            ctx.background_hz[[i for i, n in enumerate(ctx.names) if re.search(pattern, n)]] = hz
    _C["ctx"] = ctx


def run_one(job):
    seed, sign, a = job
    ctx = _C["ctx"]
    orns = np.concatenate([ctx.state["odor_left"], ctx.state["odor_right"]])
    pdm = ctx.groups["PDM-DN"]
    brain = ctx.stepper(seed)
    tr = OrnTransducer(brain, orns, gain_hz=a["gain_hz"], beta=a["beta"], tau_s=a["tau_s"],
                       inhibition_scale=a["inhibition"], log_c0=a["log_c0"], seed=seed)
    t_end = 6.0 + a["ramp_s"]
    spikes = {"rest": 0, "adapted": 0, "ramp": 0}
    for step in range(int(t_end * 1000)):
        t = step * 1e-3
        if t < 2.0:
            c = 0.0
        elif t < 6.0:
            c = a["c0"]
        else:
            c = max(0.0, min(1.0, a["c0"] + sign * a["rate"] * (t - 6.0)))
        counts = brain.advance(1.0, tr(c, 1e-3))
        n = int(counts[pdm].sum())
        if 1.0 <= t < 2.0:
            spikes["rest"] += n
        elif 5.0 <= t < 6.0:
            spikes["adapted"] += n
        elif t >= 6.0:
            spikes["ramp"] += n
    k = len(pdm)
    return {"seed": seed, "sign": sign, "rest_hz": spikes["rest"] / k, "adapted_hz": spikes["adapted"] / k,
            "ramp_hz": spikes["ramp"] / k / a["ramp_s"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fit", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--gain", action="append", default=[], help="GROUP=GAIN or name:PREFIX=GAIN postsynaptic input gain")
    p.add_argument("--bg", action="append", default=[], help="REGEX=HZ spontaneous input override")
    p.add_argument("--c0", type=float, default=0.5)
    p.add_argument("--rate", type=float, default=0.05, help="concentration change per second")
    p.add_argument("--ramp-s", type=float, default=3.0)
    p.add_argument("--gain-hz", type=float, default=150.0)
    p.add_argument("--beta", type=float, default=0.7)
    p.add_argument("--tau-s", type=float, default=1.0)
    p.add_argument("--inhibition", type=float, default=0.2)
    p.add_argument("--log-c0", type=float, default=None)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    gains = {g.rsplit("=", 1)[0]: float(g.rsplit("=", 1)[1]) for g in a.gain}
    bg = [(b.rsplit("=", 1)[0], float(b.rsplit("=", 1)[1])) for b in a.bg]
    params = {k: getattr(a, k) for k in ("c0", "rate", "ramp_s", "gain_hz", "beta", "tau_s", "inhibition", "log_c0")}
    jobs = [(s, sign, params) for s in a.seeds for sign in (-1, 1)]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_setup, initargs=(a.fit, gains, bg)) as pool:
        rows = list(pool.map(run_one, jobs))
    diff = [next(r for r in rows if r["seed"] == s and r["sign"] == -1)["ramp_hz"]
            - next(r for r in rows if r["seed"] == s and r["sign"] == 1)["ramp_hz"] for s in a.seeds]
    summary = {
        "rest_hz": round(float(np.mean([r["rest_hz"] for r in rows])), 2),
        "adapted_hz": round(float(np.mean([r["adapted_hz"] for r in rows])), 2),
        "falling_hz": round(float(np.mean([r["ramp_hz"] for r in rows if r["sign"] == -1])), 2),
        "rising_hz": round(float(np.mean([r["ramp_hz"] for r in rows if r["sign"] == 1])), 2),
        "falling_minus_rising_hz": round(float(np.mean(diff)), 2),
        "z": round(float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff)) + 1e-9)), 2),
    }
    report = {"fit": a.fit, "gains": gains, "bg": bg, "parameters": params, "summary": summary, "runs": rows}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
