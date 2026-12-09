"""Step 45: body creep check (docs/L1_MUJOCO_BODY_V1.md, pre-registered before any run).

Brain-free 120 s crawl on the step-39 body (calibrate_neural_turn_v19.BODY,
LIF hold model, identity v2 default) with the SLS Maxwell arm relaxing in
compression (current default) and not relaxing (--mujoco-param
compression_relaxation=0). Readouts per condition:
- body length (head node to tail node) min and max per 10 s window;
- B1: mean min and mean max over 100-120 s vs 20-40 s (stationary if both
  within +-2%);
- strides between A27h:A1 wave onsets (centroid displacement); B2 compares
  waves 4-5 (early) with the last 5 complete waves (late).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DURATION = 120.0


def run(relax: bool):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    import calibrate_neural_turn_v19 as v19  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    argv = v19.BODY.split() + ["--turn-hold-model", "lif"]
    if not relax:
        argv += ["--mujoco-param", "compression_relaxation=0"]
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(argv)))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    circuit = larva.circuit
    step0 = circuit.step
    mj = larva.body.mujoco
    log = []

    def step(sample, *a, **k):
        out = step0(sample, *a, **k)
        if int(round(sample.time_s * 1000)) % 100 == 0:
            n = np.asarray(mj.node_positions_m())[:, :2] * 1e6
            log.append((sample.time_s, float(np.linalg.norm(n[0] - n[-1])), n.mean(0).tolist(),
                        int(larva.protocol.spike_counts.get("premotor:A27h:A1", 0))))
        return out

    circuit.step = step
    larva.run(PlanarLinearField(baseline=0.0), posterior_touch=True, anterior_touch=False, duration_s=DURATION, record_trajectory_interval_s=1.0)
    t = np.array([x[0] for x in log])
    length = np.array([x[1] for x in log])
    cent = np.array([x[2] for x in log])
    a1 = np.array([x[3] for x in log])
    windows = []
    for w0 in range(0, int(DURATION), 10):
        m = (t >= w0) & (t < w0 + 10)
        windows.append({"t0": w0, "min_um": round(float(length[m].min()), 1), "max_um": round(float(length[m].max()), 1),
                        "advance_um": round(float(np.linalg.norm(cent[m][-1] - cent[m][0])), 1)})
    onsets = [i for i in range(1, len(a1)) if a1[i] > a1[i - 1]]
    strides = [round(float(np.linalg.norm(cent[j] - cent[i])), 1) for i, j in zip(onsets[:-1], onsets[1:])]

    def mean_of(key, lo, hi):
        return float(np.mean([w[key] for w in windows if lo <= w["t0"] < hi]))

    early_min, early_max = mean_of("min_um", 20, 40), mean_of("max_um", 20, 40)
    late_min, late_max = mean_of("min_um", 100, 120), mean_of("max_um", 100, 120)
    return {
        "compression_relaxation": relax,
        "windows": windows,
        "strides_um": strides,
        "waves": int(a1[-1]),
        "B1_min_change": round(late_min / early_min - 1.0, 4),
        "B1_max_change": round(late_max / early_max - 1.0, 4),
        "B1_stationary": abs(late_min / early_min - 1.0) <= 0.02 and abs(late_max / early_max - 1.0) <= 0.02,
        "stride_early_um": round(float(np.mean(strides[3:5])), 1),
        "stride_late_um": round(float(np.mean(strides[-5:])), 1),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(2) as pool:
        default, norelax = pool.map(run, (True, False))
    out = {"default": default, "no_compression_relaxation": norelax}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    for k, r in out.items():
        print(k, {x: r[x] for x in ("B1_min_change", "B1_max_change", "B1_stationary", "stride_early_um", "stride_late_um", "waves")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
