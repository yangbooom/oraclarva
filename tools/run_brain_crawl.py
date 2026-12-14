#!/usr/bin/env python3
"""Brain-driven crawl over the whole run, against Greaney 2026 L1 kinematics.

No odor gradient and no touch: the brain loop of ``run_brain_chemotaxis.py`` in
a uniform field. Every ms the body's segment lengths and nodes are kept, and
forward cycles are read over the full duration (no start-up cut):

- cycle: A27h:A5 spike to the next A27h:A5 spike, with A4-A1 firing once each in
  that order in between. Other intervals are not forward cycles and are counted.
  A5 is the first segment driven only by the wave; the brain's forward
  descending neurons also drive A6, which can fire many times per wave.
- cycles with a cast spike are reported apart (``cast_cycles``): Greaney's
  channels leave no room for head casts.
- per run: median over cycles of the period, the stride (centroid displacement)
  and each segment's contraction (L_max - L_min) / L_max.

Bands: Greaney calibration p10-p90 for period and stride; 39-54% contraction
(docs/STATE.md). Outputs go to the git-ignored data/local/.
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

SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
BANDS = {"period_s": (3.75, 6.12), "stride_um": (140.0, 179.5), "contraction_percent": (39.0, 54.0)}
_C: dict = {}


def _setup(fit_path, bg_hz, bg_mv, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    _C.update(ctx=ctx, steer=nav.steering_groups(ctx))


def forward_cycles(spikes):
    """(start, end) ms of A5-to-A5 intervals in which A4..A1 each fire once, in order."""
    out, rejected = [], 0
    start = spikes["A5"]
    for i, j in zip(start[:-1], start[1:]):
        inside = [[t for t in spikes[s] if i < t < j] for s in SEGS[2:]]
        if all(len(x) == 1 for x in inside) and all(p[0] < q[0] for p, q in zip(inside[:-1], inside[1:])):
            out.append((i, j))
        else:
            rejected += 1
    return out, rejected


def run_one(job):
    seed, a = job
    larva, bridges = nav.make_larva({**a, "seed": seed})
    loop = nav.BrainLoop(_C["ctx"], seed, _C["steer"], a["orn_max_hz"], bridges, a.get("transducer_hz"), a.get("transducer_kw"))
    mj = larva.body.mujoco
    step0 = mj.step
    lengths, nodes, all_nodes, heading, spikes, casts = [], [], [], [], {s: [] for s in SEGS}, []

    def step(dt):
        step0(dt)
        n = len(lengths)
        lengths.append(mj.segment_lengths_m() * 1e6)
        xy = mj.node_positions_m()[:, :2] * 1e6
        nodes.append(xy.mean(0))
        if len(nodes) % 10 == 1:
            all_nodes.append(xy.astype(np.float32))
        axis = xy[len(xy) // 2] - xy[-1]  # tail -> midpoint, as in run_brain_chemotaxis.py
        heading.append(float(np.arctan2(axis[1], axis[0])))
        for label in larva.protocol.last_spiked_labels:
            if label.startswith("premotor:A27h:"):
                spikes[label.rsplit(":", 1)[1]].append(n)
        if any(x.startswith("cast:") for x in getattr(larva.circuit, "last_spiked", ())):
            casts.append(n)

    mj.step = step
    larva.run(PlanarLinearField(baseline=a["baseline"]), posterior_touch=False, duration_s=a["duration_s"],
              record_trajectory_interval_s=1.0, descending_spike_source=loop.descending, steering_spike_source=loop.steering)
    lengths, nodes = np.array(lengths), np.array(nodes)
    heading = np.degrees(np.unwrap(heading))
    if a.get("trace_dir"):
        np.savez_compressed(Path(a["trace_dir"]) / f"seed{seed}.npz", lengths_um=lengths[::10].astype(np.float32), center_um=nodes[::10].astype(np.float32), heading_deg=heading[::10].astype(np.float32), nodes_um=np.array(all_nodes),
                            casts=casts, **{f"spikes_{s}": v for s, v in spikes.items()})
    cycles, rejected = forward_cycles(spikes)
    has_cast = [any(i <= t < j for t in casts) for i, j in cycles]

    def read(sel):
        if not sel:
            return None
        amp = {s: round(float(np.median([(x.max() - x.min()) / x.max() * 100 for x in (lengths[i:j, 9 - k] for i, j in sel)])), 1) for k, s in enumerate(SEGS)}
        return {
            "cycles": len(sel),
            "period_s": round(float(np.median([(j - i) / 1000 for i, j in sel])), 2),
            "stride_um": round(float(np.median([np.linalg.norm(nodes[j] - nodes[i]) for i, j in sel])), 1),
            "contraction_percent": amp,
            "wave_speed_seg_s": round(float(np.median([4000 / (next(t for t in spikes["A1"] if t > i) - i) for i, _ in sel])), 2),
        }

    thirds = np.linspace(0, len(nodes), 4).astype(int)
    return {
        "seed": seed,
        "all_cycles": read(cycles),
        "straight_cycles": read([c for c, k in zip(cycles, has_cast) if not k]),
        "cast_cycles": read([c for c, k in zip(cycles, has_cast) if k]),
        "stride_by_third_um": [(lambda r: None if r is None else r["stride_um"])(read([c for c in cycles if lo <= c[0] < hi])) for lo, hi in zip(thirds[:-1], thirds[1:])],
        "rejected_intervals": rejected,
        "a6_spikes_per_cycle": round(len(spikes["A6"]) / max(1, len(spikes["A5"])), 2),
        "a27h_spikes": {s: len(v) for s, v in spikes.items()},
        "cast_spikes": len(casts),
        # bouts: cast spikes less than 2 s apart are one turn (--turn-gap-s of run_brain_chemotaxis.py)
        "cast_bouts_per_min": round(60.0 / a["duration_s"] * (1 + int((np.diff(casts) > 2000).sum()) if casts else 0), 2),
        "net_heading_change_deg": round(float(heading[-1] - heading[0]), 1),
        "heading_path_5s_deg": round(float(np.abs(np.diff(heading[::5000])).sum()), 1),
        "net_um": round(float(np.linalg.norm(nodes[-1] - nodes[0])), 1),
        "path_1s_um": round(float(np.linalg.norm(np.diff(nodes[::1000], axis=0), axis=1).sum()), 1),
    }


def in_band(name, value):
    lo, hi = BANDS[name]
    return lo <= value <= hi


def summarize(rows):
    out = {"cast_bouts_per_min": round(float(np.median([r["cast_bouts_per_min"] for r in rows])), 2)}
    for key in ("all_cycles", "straight_cycles"):
        rs = [r[key] for r in rows if r[key]]
        if not rs:
            continue
        amp = {s: round(float(np.median([r["contraction_percent"][s] for r in rs])), 1) for s in SEGS}
        out[key] = {
            "runs": len(rs),
            "period_s": round(float(np.median([r["period_s"] for r in rs])), 2),
            "stride_um": round(float(np.median([r["stride_um"] for r in rs])), 1),
            "contraction_percent": amp,
            "runs_in_band": {
                "period_s": sum(in_band("period_s", r["period_s"]) for r in rs),
                "stride_um": sum(in_band("stride_um", r["stride_um"]) for r in rs),
                "contraction_percent": sum(all(in_band("contraction_percent", v) for v in r["contraction_percent"].values()) for r in rs),
            },
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    parser.add_argument("--duration-s", type=float, default=120.0)
    parser.add_argument("--baseline", type=float, default=0.5)
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=0.0)
    parser.add_argument("--forward-current-a", type=float, default=2e-10)
    parser.add_argument("--mdn-current-a", type=float, default=1.5e-10)
    nav.add_body_args(parser)
    parser.set_defaults(cast_body=True)
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-traces", action="store_true", help="keep 10 ms traces next to --out for re-analysis")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    params = {k: getattr(args, k) for k in ("duration_s", "baseline", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a")}
    params.update(nav.body_params(args))
    if args.save_traces:
        params["trace_dir"] = str(args.out.with_suffix(""))
        Path(params["trace_dir"]).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=(args.fit, args.bg_hz, args.bg_mv, args.pdm_input_gain)) as pool:
        rows = nav.run_jobs(pool, run_one, [(s, params) for s in args.seeds], args.out)
    report = {"fit": args.fit, "parameters": params, "bands": BANDS, "summary": summarize(rows), "runs": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()
    raise SystemExit(main())
