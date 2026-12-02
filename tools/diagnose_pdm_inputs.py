#!/usr/bin/env python3
"""Which presynaptic partners carry the odor-OFF signal to PDM-DN?

Runs the odor step protocol of ``probe_brain_odor_offset.py`` (spontaneous
0-3 s, odor 3-6 s, odor removed at 6 s, ORNs through ``OrnTransducer``) and a
matched no-odor control, recording every neuron. For each direct input to
PDM-DN it reports the synaptic drive change (weight x rate change) between
[5, 6) s and [6, 7) s, control corrected, summed over seeds. Brain only.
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from oraclarva.brain_body import BrainContext, OrnTransducer  # noqa: E402

WINDOWS = {"baseline": (1.0, 3.0), "on_late": (5.0, 6.0), "after_step": (6.0, 7.0)}
_C: dict = {}


def _setup(fit_path, gains, bg=()):
    ctx = BrainContext.load(fit_path, 100.0, 6.0, gains)
    for pattern, hz in bg:
        idx = [i for i, n in enumerate(ctx.names) if re.search(pattern, n)]
        ctx.background_hz = ctx.background_hz.copy()
        ctx.background_hz[idx] = hz
    _C["ctx"] = ctx


def run_one(job):
    seed, odor = job
    ctx = _C["ctx"]
    orns = np.concatenate([ctx.state["odor_left"], ctx.state["odor_right"]])
    brain = ctx.stepper(seed)
    orn = OrnTransducer(brain, orns, gain_hz=150.0)
    total = {w: np.zeros(len(ctx.names)) for w in WINDOWS}
    for step in range(7000):
        t = step * 1e-3
        level = 0.0 if (not odor or t < 3.0) else (1.0 if t < 6.0 else 0.0)
        counts = brain.advance(1.0, orn(level, 1e-3))
        for w, (a, b) in WINDOWS.items():
            if a <= t < b:
                total[w] += counts
    return seed, odor, {w: (v / (WINDOWS[w][1] - WINDOWS[w][0])).tolist() for w, v in total.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fit", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--gain", action="append", default=[], help="GROUP=GAIN postsynaptic input gain (repeatable)")
    p.add_argument("--bg", action="append", default=[], help="REGEX=HZ spontaneous input for neurons whose name matches (repeatable)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--quiet", action="store_true", help="print only the summary")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    gains = {g.split("=")[0]: float(g.split("=")[1]) for g in a.gain}
    bg = [(b.rsplit("=", 1)[0], float(b.rsplit("=", 1)[1])) for b in a.bg]
    _setup(a.fit, gains, bg)
    ctx = _C["ctx"]
    pdm = ctx.groups["PDM-DN"]
    jobs = [(s, o) for s in a.seeds for o in (True, False)]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_setup, initargs=(a.fit, gains, bg)) as pool:
        rows = list(pool.map(run_one, jobs))
    delta = {}
    drive = []
    for s in a.seeds:
        o = next(r[2] for r in rows if r[0] == s and r[1])
        c = next(r[2] for r in rows if r[0] == s and not r[1])
        d = (np.array(o["after_step"]) - np.array(o["on_late"])) - (np.array(c["after_step"]) - np.array(c["on_late"]))
        on = (np.array(o["on_late"]) - np.array(o["baseline"])) - (np.array(c["on_late"]) - np.array(c["baseline"]))
        w = ctx.network(s).weights[:, pdm].toarray().sum(axis=1)  # mV per spike onto both PDM-DNs
        drive.append({"w": w, "off": d, "on": on, "base": np.array(c["baseline"])})
    w = np.mean([x["w"] for x in drive], axis=0)
    off = np.mean([x["off"] for x in drive], axis=0)
    on = np.mean([x["on"] for x in drive], axis=0)
    base = np.mean([x["base"] for x in drive], axis=0)
    pre = np.flatnonzero(np.abs(w) > 0)
    contrib = [(float(w[i] * off[i]), int(i)) for i in pre]
    contrib.sort(key=lambda t: -abs(t[0]))
    rows_out = [
        {
            "name": ctx.names[i],
            "weight_mv": round(float(w[i]), 3),
            "rate_baseline_hz": round(float(base[i]), 2),
            "rate_change_odor_on_hz": round(float(on[i]), 2),
            "rate_change_after_off_hz": round(float(off[i]), 2),
            "drive_change_off_mv_per_s": round(c, 2),
            "drive_change_on_mv_per_s": round(float(w[i] * on[i]), 2),
        }
        for c, i in contrib[: a.top]
    ]
    summary = {
        "n_inputs": int(pre.size),
        "pdm_rate_change_off_hz": round(float(off[pdm].mean()), 2),
        "pdm_rate_change_on_hz": round(float(on[pdm].mean()), 2),
        "pdm_baseline_hz": round(float(base[pdm].mean()), 2),
        "pdm_after_off_minus_baseline_hz": round(float(np.mean([
            (np.array(next(r[2] for r in rows if r[0] == s and r[1])["after_step"])[pdm].mean()
             - np.array(next(r[2] for r in rows if r[0] == s and r[1])["baseline"])[pdm].mean())
            for s in a.seeds])), 2),
        "total_drive_off_exc": round(float(sum(c for c, i in contrib if w[i] > 0)), 1),
        "total_drive_off_inh": round(float(sum(c for c, i in contrib if w[i] < 0)), 1),
        "total_drive_on": round(float(np.sum(w[pre] * on[pre])), 1),
        "baseline_drive_exc": round(float(np.sum(np.clip(w, 0, None) * base)), 1),
        "baseline_drive_inh": round(float(np.sum(np.clip(w, None, 0) * base)), 1),
    }
    report = {"fit": a.fit, "gains": gains, "summary": summary, "top_inputs": rows_out}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"] if a.quiet else report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
