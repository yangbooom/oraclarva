"""Step 51: closed-loop neural crawl (brain-free) against Greaney L1 kinematics.

Runs the current chemotaxis body (calibrate_neural_turn_v19.BODY, LIF hold)
with axial parameter overrides and reports, over the late part of the run:
period, stride, per-segment contraction amplitude, A6-A1 wave speed, segment
timing (20-80% shortening, hold above 80%, 20-80% re-extension) and back-slip
(backward node travel per cycle, mean over T3-A7 nodes). Greaney calibration
medians for the timing fields come from segment length traces
(comboResults.mat); published bands from data/validation.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
# 20-80% shortening, hold, 20-80% re-extension (s), medians of 12 calibration animals
TIMING = {"A6": (0.51, 0.99, 0.54), "A5": (0.67, 0.99, 0.57), "A4": (0.72, 0.85, 0.50),
          "A3": (0.61, 0.73, 0.53), "A2": (0.51, 0.67, 0.65), "A1": (0.41, 0.61, 0.59)}


def timing(x, dt):
    i = max(1, int(np.argmin(x)))
    s = (x[0] - x[: i + 1]) / (x[0] - x[i])
    r = (x[i:] - x[i]) / (x[i:].max() - x[i])
    t20, t80, u20, u80 = (int(np.argmax(v >= f)) for v, f in ((s, 0.2), (s, 0.8), (r, 0.2), (r, 0.8)))
    return (t80 - t20) * dt, (i + u20 - t80) * dt, (u80 - u20) * dt


def bursts(counts, gap=1000):
    t = np.flatnonzero(np.diff(counts) > 0)
    return t[np.r_[True, np.diff(t) > gap]] if len(t) else t


def run(job):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    import calibrate_neural_turn_v19 as v19  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    extra, duration, start = job
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(v19.BODY.split() + ["--turn-hold-model", "lif", *extra])))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    mj = larva.body.mujoco
    step0 = mj.step
    lengths, nodes, waves = [], [], []

    def step(dt):
        step0(dt)
        lengths.append(mj.segment_lengths_m() * 1e6)
        nodes.append(mj.node_positions_m()[:, :2] * 1e6)
        waves.append([larva.protocol.spike_counts.get(f"premotor:A27h:{s}", 0) for s in SEGS])

    mj.step = step
    larva.run(PlanarLinearField(baseline=0.0), posterior_touch=True, anterior_touch=False, duration_s=duration, record_trajectory_interval_s=1.0)
    lengths, nodes, waves = np.array(lengths), np.array(nodes), np.array(waves)
    on = {s: bursts(waves[:, k]) for k, s in enumerate(SEGS)}
    a6 = on["A6"][on["A6"] >= start * 1000]
    out = {"extra": list(extra), "waves": int(len(on["A1"]))}
    if len(a6) < 3:
        return {**out, "failed": "fewer than 3 waves after start"}
    period = float(np.diff(a6).mean() / 1000)
    center = nodes.mean(1)
    out["period_s"] = round(period, 2)
    out["stride_um"] = round(float(np.mean(np.linalg.norm(np.diff(center[a6], axis=0), axis=1))), 1)
    lag, amp, tim = [], {}, {}
    for s in SEGS:
        t = on[s][on[s] >= a6[0]]
        col = 9 - SEGS.index(s)
        cycles = [lengths[i:j, col] for i, j in zip(t[:-1], t[1:])]
        amp[s] = round(float(np.mean([(x.max() - x.min()) / x.max() * 100 for x in cycles])), 1)
        tim[s] = [round(float(v), 2) for v in np.mean([timing(x, 1e-3) for x in cycles], 0)]
    for i in a6[:-1]:
        nxt = on["A1"][on["A1"] > i]
        if len(nxt):
            lag.append((nxt[0] - i) / 1000)
    out["wave_speed_seg_s"] = round(5 / float(np.mean(lag)), 2)
    out["lag_by_link_s"] = {f"{p}-{q}": round(float(np.mean([on[q][on[q] > i][0] - i for i in on[p] if i >= a6[0] and (on[q] > i).any()])) / 1000, 2) for p, q in zip(SEGS[:-1], SEGS[1:])}
    out["amplitude_percent"], out["timing_s"] = amp, tim
    out["timing_error"] = [round(float(v), 2) for v in np.abs(np.log(np.array([tim[s] for s in SEGS]) / np.array([TIMING[s] for s in SEGS]))).mean(0)]
    move = center[a6[-1]] - center[a6[0]]
    along = np.diff(nodes[a6[0]: a6[-1]] @ (move / max(1e-9, np.linalg.norm(move))), axis=0)
    out["back_slip_um"] = round(float((np.where(along < 0, -along, 0).sum(0) / (len(a6) - 1))[3:11].mean()), 1)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--excitation", type=float, nargs="+", default=[1500.0])
    parser.add_argument("--delay", type=float, nargs="+", default=[0.59])
    parser.add_argument("--duration-s", type=float, default=40.0)
    parser.add_argument("--start-s", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--extra", default="", help="more body arguments, as one string")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    jobs = [((*args.extra.split(), "--axial-param", f"muscle_event_excitation={e:g}", "--axial-param", f"forward_intersegmental_delay_s={d:g}"), args.duration_s, args.start_s)
            for e in args.excitation for d in args.delay]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(run, j) for j in jobs]):
            rows.append(future.result())
            args.out.write_text(json.dumps(rows, indent=1))
            r = rows[-1]
            print(" ".join(x for x in r["extra"] if "=" in x), {k: v for k, v in r.items() if k not in ("extra", "timing_s")}, flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()
    raise SystemExit(main())
