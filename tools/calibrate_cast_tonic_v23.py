"""Step 36: cancel the resting gate drive so only odor decrease starts a cast bout (docs/L1_MUJOCO_BODY_V1.md).

Pre-registered 2026-12-08, before any run of this script.

Step 36 diagnostic (one seed, cell g 3.6e-11 / b 0 of step 35c): bouts are
clock-like (~4 s apart, onset not preceded by odor decrease more than
chance) because with tonic fraction 0.5 the resting net gate drive (~3.2
gate units) sits just under the cast threshold (~4.2), so background noise
starts a bout whenever odor stops rising and adaptation paces them at
~14-16 /min. The accepting sweep comes last in a bout (last spike / hold up
side ~70-75%), but the next bout overwrites it ~2 s later.

Assay as step 35c (oracle gate K 300, chemo_v14 body, fast ORN, LIF hold,
steering current 0, b 0, cast background 200 Hz x 5e-11 A), varying the
cast tonic fraction f (fraction of the steady gate trace subtracted) and the
gate current g. Cells: control (f 0.5, g 3.6e-11 = step 35c) and f 1.0 x g
{3.6, 4.8, 6.0}e-11. Bracketed by a no-odor pilot on seed 2 (not a test
seed): f 0.75 cast at 13-20 bouts/min at rest; f 1.0 gave mostly 1-3 spike
noise blips (34-131 cast spikes per 60 s vs 518 at f 0.5).
Seeds not used by steps 35-36: gradient seeds 4-5 x bearings 90, 270, 120 s;
no odor seeds 4, 5, 6, 60 s.

Bout = cast spikes (cast:left + cast:right) with gaps < 1 s and >= 10 spikes
(smaller = blip, counted separately), logged every 10 ms. Bout rates count
bouts starting at >= 5 s (the tonic trace starts at 0).
Readouts per cell:
  B  no-odor bout rate, mean over the 3 runs (/min);
  N  mean NI (1 s path) over the 4 gradient runs;
  L  late |bearing| = median |bearing| (body axis) over the last 30 s.
Pass (non-control cells): N > 0.15 AND N > control N AND late |bearing|
below the control's in >= 3/4 paired runs (same seed and bearing) AND
B <= 4.75 /min. Pick: smallest g. A pass goes to confirmation on further
unseen seeds and the full 4-bearing assay; none -> report which fails.
Mechanism readouts (reported): fraction of onsets preceded by dC/dt < 0
(0.5 s), persistence (heading change towards up-gradient from one bout
onset to the next, median per run), last-spike side vs up-gradient,
gradient bout rate, blips.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import cos, radians, sin

import numpy as np

import calibrate_cast_gate_v20 as v20
import calibrate_cast_gate_v21 as v21

CELLS = ((0.5, 3.6e-11), (1.0, 3.6e-11), (1.0, 4.8e-11), (1.0, 6.0e-11))
CONTROL = (0.5, 3.6e-11)
MIN_BOUT_SPIKES = 10


def run(job):
    import diagnose_oracle_gate as og  # noqa: PLC0415
    import run_brain_chemotaxis as rc  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415

    f, g, seed, bearing, duration = job
    p = v20._params(g, 0.0)
    p["duration_s"] = duration
    p["cast_overrides"]["cast_generator"].update(
        background_hz=v21.BACKGROUND_HZ, background_current_a=v21.BACKGROUND_A, tonic_fraction=f)
    cap, trace = {}, []
    mk0 = nav.make_larva

    def mk(a, *x, **k):
        larva, br = mk0(a, *x, **k)
        cap["larva"] = larva
        run0 = larva.run

        def run_(*xx, **kk):
            r = run0(*xx, **kk)
            cap["r"] = r
            return r

        larva.run = run_
        return larva, br

    nav.make_larva = rc.nav.make_larva = mk
    desc0 = og.OracleLoop.descending

    def desc(self, t, dt, fs):
        out = desc0(self, t, dt, fs)
        if int(round(t * 1000)) % 10 == 0 and "larva" in cap:
            c = cap["larva"].circuit.spike_counts
            trace.append((t, int(c.get("cast:left", 0)), int(c.get("cast:right", 0)), float(self._d)))
        return out

    og.OracleLoop.descending = desc
    try:
        row = rc.run_one((seed, bearing, p))
    finally:
        og.OracleLoop.descending = desc0
        nav.make_larva = rc.nav.make_larva = mk0
    T = np.array(trace, dtype=float)
    t = T[:, 0]
    dl, dr = np.diff(T[:, 1], prepend=0.0), np.diff(T[:, 2], prepend=0.0)
    idx = np.flatnonzero(dl + dr > 0)
    bouts = []
    if len(idx):
        s0 = p0 = idx[0]
        for i in idx[1:]:
            if t[i] - t[p0] > 1.0:
                bouts.append((s0, p0))
                s0 = i
            p0 = i
        bouts.append((s0, p0))
    # pilot (no odor, seed 2): at f 1.0 most "bouts" were 1-3 spike noise
    # blips; a bout must have >= MIN_BOUT_SPIKES cast spikes to count.
    blips = sum(1 for a, b in bouts if (dl[a:b + 1] + dr[a:b + 1]).sum() < MIN_BOUT_SPIKES)
    bouts = [(a, b) for a, b in bouts if (dl[a:b + 1] + dr[a:b + 1]).sum() >= MIN_BOUT_SPIKES]
    S = cap["r"].trajectory_samples
    st = np.array([s["time_s"] for s in S])
    nodes = [np.asarray(s["nodes_um"])[:, :2] for s in S]
    body = np.degrees(np.unwrap([np.arctan2(*(n[4] - n[8])[::-1]) for n in nodes]))
    out = {"f": f, "g": g, "seed": seed, "bearing": bearing, "duration_s": duration,
           "bouts": len(bouts), "blips": blips, "bout_onsets_s": [round(float(t[a]), 2) for a, _ in bouts],
           # bout rate excludes the first 5 s: the tonic trace starts at 0, so
           # every run casts at the start regardless of odor
           "bouts_per_min": sum(1 for a, _ in bouts if t[a] >= 5.0) / ((duration - 5.0) / 60.0),
           "bout_duration_median_s": float(np.median([t[b] - t[a] for a, b in bouts])) if bouts else None,
           "ni1s": row["navigation_index_1s"], "cast_spikes": row["cast_spikes"],
           "net_heading_change_deg": float(body[-1] - body[0])}
    late = [(a, b) for a, b in bouts if t[a] >= 5.0]
    # odor-triggered onsets: mean dC/dt over the 0.5 s before onset < 0
    out["onsets_after_decrease"] = sum(1 for a, _ in late if T[max(0, a - 50):a, 3].mean() < 0) if late else 0
    out["onsets_counted"] = len(late)
    if bearing is not None:
        gdeg = rc.wrap_deg(rc.START_HEADING_DEG - bearing)
        gv = np.array([cos(radians(gdeg)), sin(radians(gdeg))])
        last_up = 0
        for a, b in bouts:
            k = min(int(np.searchsorted(st, t[a])), len(st) - 1)
            h = nodes[k][0] - nodes[k][8]
            up = "left" if h[0] * gv[1] - h[1] * gv[0] > 0 else "right"
            last = "left" if dl[b] > 0 and dr[b] == 0 else ("right" if dr[b] > 0 and dl[b] == 0 else None)
            last_up += last == up
        out["last_spike_up"] = last_up
        # persistence: heading change from each bout onset to the next onset,
        # signed positive towards up-gradient (|bearing| decreasing)
        bear = np.array([float(rc.wrap_deg(x - gdeg)) for x in body])
        on = [min(int(np.searchsorted(st, t[a])), len(st) - 1) for a, _ in bouts]
        pers = [abs(bear[i]) - abs(bear[j]) for i, j in zip(on[:-1], on[1:])]
        out["persistence_deg_median"] = float(np.median(pers)) if pers else None
        b0 = float(bear[0])
        b1 = float(np.median(np.abs(bear[st >= st[-1] - 30.0])))
        out["bearing_start_deg"], out["bearing_end_deg"] = b0, b1
        out["heading_towards"] = abs(b1) < abs(b0)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(v20.R / "mujoco_v1/calib_cast_tonic_v23.json"))
    args = parser.parse_args(argv)
    jobs = []
    for f, g in CELLS:
        jobs += [(f, g, s, x, 120.0) for s in (4, 5) for x in (90.0, 270.0)]
        jobs += [(f, g, s, None, 60.0) for s in (4, 5, 6)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=v20._init) as pool:
        rows = list(pool.map(run, jobs))
    table = {}
    ctrl = {(r["seed"], r["bearing"]): r for r in rows if (r["f"], r["g"]) == CONTROL and r["bearing"] is not None}
    for f, g in CELLS:
        rs = [r for r in rows if r["f"] == f and r["g"] == g]
        grad = [r for r in rs if r["bearing"] is not None]
        none = [r for r in rs if r["bearing"] is None]
        n_on = sum(r["onsets_counted"] for r in grad)
        v = {"B": float(np.mean([r["bouts_per_min"] for r in none])),
             "blips_per_run_no_odor": float(np.mean([r["blips"] for r in none])),
             "N": float(np.mean([r["ni1s"] for r in grad])),
             "late_abs_bearing": [round(r["bearing_end_deg"], 1) for r in grad],
             "beats_control": sum(r["bearing_end_deg"] < ctrl[(r["seed"], r["bearing"])]["bearing_end_deg"] for r in grad),
             "gradient_bouts_per_min": float(np.mean([r["bouts_per_min"] for r in grad])),
             "onsets_after_decrease": "%d/%d" % (sum(r["onsets_after_decrease"] for r in grad), n_on),
             "persistence_deg_median": [r["persistence_deg_median"] for r in grad],
             "last_spike_up": "%d/%d" % (sum(r["last_spike_up"] for r in grad), sum(r["bouts"] for r in grad))}
        ctrl_n = float(np.mean([r["ni1s"] for r in ctrl.values()]))
        v["pass"] = bool((f, g) != CONTROL and v["N"] > 0.15 and v["N"] > ctrl_n and v["beats_control"] >= 3 and v["B"] <= 4.75)
        table["f=%g g=%g" % (f, g)] = v
        print("f %.2f g %.1e  no-odor bouts %.2f /min (blips %.1f/run)  gradient bouts %.2f /min  NI %.3f  late |bearing| %s  beats control %d/4  onsets after decrease %s  last spike up %s  persistence %s%s" % (
            f, g, v["B"], v["blips_per_run_no_odor"], v["gradient_bouts_per_min"], v["N"], v["late_abs_bearing"], v["beats_control"],
            v["onsets_after_decrease"], v["last_spike_up"], v["persistence_deg_median"], "  PASS" if v["pass"] else ""), flush=True)
    passing = sorted((k for k, v in table.items() if v["pass"]))
    print("pick", passing[0] if passing else None)
    with open(args.out, "w") as fh:
        json.dump({"table": table, "runs": rows}, fh, indent=1)
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
