"""Step 40a: graded cast effector by premotor recruitment levels (docs/L1_MUJOCO_BODY_V1.md).

Pre-registered 2026-12-09 (docs, step 40a), before any run of this script.

Isolated assay, brain-free, as calibrate_neural_turn_v19 (body v1.3, cast body,
thoracic homolog T2 T3 with forward wave), LIF turn hold OFF, no touch: exact
cast spike counts by 2e-9 A pulses into cast:left every 20 ms from 0.5 s
(one pulse = one cast spike, step 40 prep 4). Doses 1, 3, 6, 16, 61 pulses,
12 s each. Grid: premotor levels K 4, level weight ratio r {0.10, 0.15,
0.20, 0.30}; reference K 1 (current model).
Targets: E1 1 pulse -> head peak <= 30 deg; E2 61 pulses -> head peak >= 53
deg (L2 first head sweep, Lahiri 2011); E3 head peak non-decreasing with
dose; E4 posterior-touch crawl control (no casts, 50 s) keeps the K 1 wave
count and net displacement within 5%.
Pick: the largest r meeting E1-E4. None -> negative, report which fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOSES = (1, 3, 6, 16, 61)
RATIOS = (0.10, 0.15, 0.20, 0.30)
LEVELS = 4
PULSE_A = 2e-9


def run(job):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    import calibrate_neural_turn_v19 as v19  # noqa: PLC0415
    import run_brain_odor_navigation as nav  # noqa: PLC0415
    from oraclarva.steering import PlanarLinearField  # noqa: PLC0415

    levels, ratio, n, touch, duration = job
    argv = v19.BODY.split() + ["--premotor-levels", str(levels), "--premotor-level-weight-ratio", str(ratio)]
    parser = argparse.ArgumentParser()
    nav.add_body_args(parser)
    args = dict(nav.body_params(parser.parse_args(argv)))
    args.update(steering_current_a=2e-10, forward_current_a=2e-10, mdn_current_a=1.5e-10, orn_max_hz=150, touch_onset_s=2.0)
    larva, _ = nav.make_larva(args)
    circuit = larva.circuit
    step0, index = circuit.step, circuit.index_by_id
    pulses = {500 + 20 * k for k in range(n)}

    def step(sample, *a, **k):
        if int(round(sample.time_s * 1000)) in pulses:
            circuit.network.excitatory_current_a[index["cast:left"]] += PULSE_A
        return step0(sample, *a, **k)

    circuit.step = step
    result = larva.run(PlanarLinearField(baseline=0.0), posterior_touch=touch, anterior_touch=False,
                       duration_s=duration, record_trajectory_interval_s=0.05)
    samples = result.trajectory_samples
    nodes = np.array([np.asarray(s["nodes_um"])[:, :2] for s in samples])
    a0 = np.degrees(np.arctan2(*(nodes[0][0] - nodes[0][-1])[::-1]))

    def rel(v):
        return float((np.degrees(np.arctan2(v[1], v[0])) - a0 + 180.0) % 360.0 - 180.0)

    head = np.array([(rel(x[0] - x[4]) - rel(x[4] - x[-1]) + 180.0) % 360.0 - 180.0 for x in nodes])
    centers = nodes.mean(axis=1)
    return {"levels": levels, "ratio": ratio, "pulses": n, "touch": touch,
            "cast_spikes": int(circuit.spike_counts.get("cast:left", 0)),
            "head_peak_deg": round(float(np.max(np.abs(head))), 1),
            "time_over_30_s": round(float((np.abs(head) > 30.0).sum() * 0.05), 2),
            "net_um": round(float(np.linalg.norm(centers[-1] - centers[0])), 1),
            "a27h_a1": int(result.axial_spike_counts.get("premotor:A27h:A1", 0))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_cast_effector_v24.json")
    a = parser.parse_args(argv)
    cells = [(1, 1.0)] + [(LEVELS, r) for r in RATIOS]
    jobs = [(k, r, n, False, 12.0) for k, r in cells for n in DOSES] + [(k, r, 0, True, 50.0) for k, r in cells]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(run, jobs))
    ref = next(x for x in rows if x["levels"] == 1 and x["touch"])
    table = {}
    for k, r in cells:
        dose = [x for x in rows if (x["levels"], x["ratio"]) == (k, r) and not x["touch"]]
        crawl = next(x for x in rows if (x["levels"], x["ratio"]) == (k, r) and x["touch"])
        peaks = [x["head_peak_deg"] for x in sorted(dose, key=lambda x: x["pulses"])]
        v = {"head_peak_by_dose": dict(zip(DOSES, peaks)),
             "cast_spikes_by_dose": [x["cast_spikes"] for x in sorted(dose, key=lambda x: x["pulses"])],
             "crawl_waves": crawl["a27h_a1"], "crawl_net_um": crawl["net_um"]}
        v["E1"] = peaks[0] <= 30.0
        v["E2"] = peaks[-1] >= 53.0
        v["E3"] = all(b >= a - 1.0 for a, b in zip(peaks, peaks[1:]))
        v["E4"] = crawl["a27h_a1"] == ref["a27h_a1"] and abs(crawl["net_um"] - ref["net_um"]) <= 0.05 * ref["net_um"]
        v["eligible"] = k > 1 and v["E1"] and v["E2"] and v["E3"] and v["E4"]
        table["K%d r%g" % (k, r)] = v
        print("K %d r %.2f  head peak by dose %s  crawl waves %d net %.0f  E1 %s E2 %s E3 %s E4 %s%s" % (
            k, r, peaks, crawl["a27h_a1"], crawl["net_um"], v["E1"], v["E2"], v["E3"], v["E4"], "  ELIGIBLE" if v["eligible"] else ""), flush=True)
    eligible = sorted((key for key, v in table.items() if v["eligible"]), key=lambda s: -float(s.split("r")[1]))
    print("pick", eligible[0] if eligible else None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"table": table, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()
    raise SystemExit(main())
