#!/usr/bin/env python3
"""Open-loop PDM-DN transfer function for the cast gate (brain only; docs/L1_MUJOCO_BODY_V1.md, step 38).

Same brain and ORN transducers as run_brain_chemotaxis.py with the chemo_v14
flags (background 100 Hz / 6 mV, PDM-DN input gain 12, transducer 48000 Hz,
beta 1, tau 1 s, inhibition 0.05), both sides at the same concentration (a
straight run). Each job: adapted at c0 = 0.5 for 10 s (transducers reset to
c0), then a constant dC/dt for 30 s. dC/dt values: a run at the model's crawl
speed in the 100/m gradient (16 um/s -> 1.6e-3 /s) up and down, 0, and a
head-sweep scale (1e-2 /s) up and down.

Readouts over the 30 s: PDM-DN rate (Hz per neuron, as pdm_hz_mean in the
chemotaxis rows), and the cast gate trace (PDM-DN spike count per ms, leaky
with tau 0.5 s, as SteeringCircuit.cast_gate): mean, p50, p90, p99, and the
fraction of time g * gate exceeds 150 pA for the step-38 gate currents.

--tonic-taus (step 39 follow-up): also the adaptive-threshold drive
g * (gate - tonic * gate_tau / tau) with f 1, the tonic trace starting at
--tonic-init-gate (gate units) at t = 0 and integrating through the 10 s
pre-roll. Reported per tau and g in TONIC_GATES: upward crossings of 150 pA
per minute in the first 10 s of the test, the last 30 s, and overall.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from oraclarva.brain_body import BrainContext, OrnTransducer  # noqa: E402

RATES = (-1e-2, -1.6e-3, 0.0, 1.6e-3, 1e-2)
GATES = (1.0e-11, 1.1e-11, 1.2e-11, 1.35e-11, 1.5e-11, 3.0e-11, 3.6e-11)
THRESHOLD_A = 150e-12
TONIC_GATES = (2.0e-11, 2.5e-11, 3.0e-11, 3.6e-11)
_C: dict = {}


def _setup(fit):
    _C["ctx"] = BrainContext.load(fit, 100.0, 6.0, {"PDM-DN": 12.0})


def _crossings(above, minutes):
    on = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    kept, last = 0, -10**9
    for i in on:
        if i - last >= 500:
            kept += 1
            last = i
    return kept / minutes


def run_one(job):
    seed, rate, test_s, taus, init = job
    ctx = _C["ctx"]
    brain = ctx.stepper(seed)
    pdm = ctx.groups["PDM-DN"]
    kw = dict(beta=1.0, tau_s=1.0, inhibition_scale=0.05)
    left = OrnTransducer(brain, ctx.state["odor_left"], gain_hz=48000.0, seed=seed, **kw)
    right = OrnTransducer(brain, ctx.state["odor_right"], gain_hz=48000.0, seed=seed + 7919, **kw)
    c0 = 0.5
    left.reset(c0)
    right.reset(c0)
    decay = exp(-1e-3 / 0.5)
    gate, trace, total = 0.0, [], 0
    tonic = {tau: init * tau / 0.5 for tau in taus}
    tonic_trace = {tau: [] for tau in taus}
    tonic_decay = {tau: exp(-1e-3 / tau) for tau in taus}
    for step in range(int(round((10.0 + test_s) * 1000))):
        t = step * 1e-3
        c = c0 if t < 10.0 else max(0.0, min(1.0, c0 + rate * (t - 10.0)))
        rates = {}
        rates.update(left(c, 1e-3))
        rates.update(right(c, 1e-3))
        n = int(brain.advance(1.0, rates)[pdm].sum())
        gate = gate * decay + n
        for tau in taus:
            tonic[tau] = tonic[tau] * tonic_decay[tau] + n
        if t >= 10.0:
            trace.append(gate)
            for tau in taus:
                tonic_trace[tau].append(gate - tonic[tau] * 0.5 / tau)
            total += n
    trace = np.array(trace)
    out = {"seed": seed, "rate": rate, "test_s": test_s, "pdm_hz": total / len(pdm) / test_s,
           "gate_mean": float(trace.mean()), "gate_p50": float(np.percentile(trace, 50)),
           "gate_p90": float(np.percentile(trace, 90)), "gate_p99": float(np.percentile(trace, 99))}
    out["frac_above"] = {"%g" % g: float(np.mean(g * trace > THRESHOLD_A)) for g in GATES}
    # upward crossings per minute (with 0.5 s refractory): a proxy for the bout hazard
    out["crossings_per_min"] = {}
    for g in GATES:
        above = g * trace > THRESHOLD_A
        on = np.flatnonzero(above[1:] & ~above[:-1]) + 1
        kept, last = 0, -10**9
        for i in on:
            if i - last >= 500:
                kept += 1
                last = i
        out["crossings_per_min"]["%g" % g] = kept / (test_s / 60.0)
    out["tonic"] = {}
    for tau in taus:
        d = np.array(tonic_trace[tau])
        out["tonic"]["%g" % tau] = {
            "excess_mean": float(d.mean()), "excess_p99": float(np.percentile(d, 99)),
            "crossings_per_min": {"%g" % g: {
                "first10": _crossings(g * d[:10000] > THRESHOLD_A, 10.0 / 60.0),
                "last30": _crossings(g * d[-30000:] > THRESHOLD_A, 0.5),
                "all": _crossings(g * d > THRESHOLD_A, test_s / 60.0)} for g in TONIC_GATES}}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fit", default=str(ROOT / "data/local/l1em_public_connectome/runs/control/joint_v7_orn/fit_intact.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/pdm_transfer.json")
    p.add_argument("--rates", type=float, nargs="+", default=list(RATES))
    p.add_argument("--test-s", type=float, default=30.0)
    p.add_argument("--tonic-taus", type=float, nargs="*", default=[])
    p.add_argument("--tonic-init-gate", type=float, default=0.0)
    a = p.parse_args(argv)
    jobs = [(s, r, a.test_s, tuple(a.tonic_taus), a.tonic_init_gate) for r in a.rates for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_setup, initargs=(a.fit,)) as pool:
        rows = list(pool.map(run_one, jobs))
    for r in a.rates:
        rs = [x for x in rows if x["rate"] == r]
        print("dC/dt %+8.4f  PDM %.2f Hz  gate mean %.2f p50 %.2f p90 %.2f p99 %.2f  frac>thr %s" % (
            r, np.mean([x["pdm_hz"] for x in rs]), np.mean([x["gate_mean"] for x in rs]), np.mean([x["gate_p50"] for x in rs]),
            np.mean([x["gate_p90"] for x in rs]), np.mean([x["gate_p99"] for x in rs]),
            {g: round(float(np.mean([x["frac_above"][g] for x in rs])), 3) for g in rs[0]["frac_above"]}))
        print("      crossings/min:", {g: round(float(np.mean([x["crossings_per_min"][g] for x in rs])), 1) for g in rs[0]["crossings_per_min"]})
    for tau in a.tonic_taus:
        for r in a.rates:
            for x in (x for x in rows if x["rate"] == r):
                c = x["tonic"]["%g" % tau]["crossings_per_min"]
                print("tau %4g dC/dt %+8.4f seed %3d excess mean %+.2f p99 %.2f  crossings/min first10/last30: %s" % (
                    tau, r, x["seed"], x["tonic"]["%g" % tau]["excess_mean"], x["tonic"]["%g" % tau]["excess_p99"],
                    {g: "%.0f/%.0f" % (v["first10"], v["last30"]) for g, v in c.items()}))
    a.out.write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()
    raise SystemExit(main())
