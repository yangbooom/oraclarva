"""Gate-driven cast initiation: does sweep acceptance alone choose direction? (docs/L1_MUJOCO_BODY_V1.md, step 35)

Pre-registered 2026-12-08, before any run of this script.

Step 34: in every chemo run so far the casts were started by the steering-DN
input onto the cast neurons; the PDM-DN gate alone never reaches threshold
(net trace ~3 x 1.2e-11 A ~ 40 pA vs ~150 pA). The bilateral path therefore
owns initiation and direction, and it needs the slow ORN while the gate needs
the fast one. L1 larvae choose turn direction from head-sweep acceptance;
bilateral input only refines it (Louis et al. 2008; Gomez-Marin & Louis 2014).

Assay: oracle gate (diagnose_oracle_gate.OracleLoop, K 300: an ideal
odor-decrease signal, so this tests the body + cast generator + hold, not the
brain's PDM-DN), chemo_v14 body (body v1.3, step-30 flags, fast ORN = model of
record) with the LIF turn hold, steering current 0 (no direct bilateral bend).
Grid: gate current g {2.4, 3.6, 4.8, 6.0}e-11 A x steering-DN -> cast input b
{0, 3e-11} A (b = 0: acceptance alone; 3e-11: a weak bilateral bias, 0.3 x
the current 1e-10).
Runs (60 s): no odor, train seed 0; gradient 100/m at bearings 90 and 270,
train seeds 0-1.
Targets: T1 no-odor turn rate in [2.4, 4.75] /min (the band of the chemo_v7
rule); T2 mean NI (1 s path) over the gradient runs > 0.15; T3 fraction of
turns improving bearing over the gradient runs >= 0.6.
Eligible: T1, T2, T3. Pick: smallest b (acceptance alone first), then the
smallest g. The pick goes to the full oracle assay (4 bearings x seeds 0-3,
120 s, NI > 0.15) as a separate pre-registered run. None eligible ->
negative; report which target fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data/local/l1em_public_connectome/runs/control"
GATES = (2.4e-11, 3.6e-11, 4.8e-11, 6.0e-11)
BIASES = (0.0, 3e-11)
DURATION_S = 60.0
_P: dict = {}


def _init():
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
    os.environ["ORACLE_K"] = "300"
    import diagnose_oracle_gate as og  # noqa: PLC0415

    og.init(str(R / "joint_v7_orn/fit_intact.json"), 100.0, 6.0, 12.0)


def _params(g, b):
    import run_brain_odor_navigation as nav  # noqa: PLC0415

    body = (R / "mujoco_v1/chemo_v14/run.sh").read_text().split('BODY="')[1].split('"')[0].split()
    body += ["--turn-hold-model", "lif", "--steering-current-a", "0", "--gate-current-a", str(g), "--cast-steering-input-a", str(b)]
    q = argparse.ArgumentParser()
    for x in ("--steering-current-a", "--forward-current-a", "--mdn-current-a"):
        q.add_argument(x, type=float)
    q.add_argument("--pdm-input-gain", type=float)
    nav.add_body_args(q)
    a = q.parse_args(body)
    p = dict(duration_s=DURATION_S, gradient=100.0, baseline=0.5, turn_gap_s=2.0, orn_max_hz=150.0,
             steering_current_a=a.steering_current_a, forward_current_a=a.forward_current_a, mdn_current_a=a.mdn_current_a)
    p.update(nav.body_params(a))
    p["cast_body"] = True
    return p


def run(job):
    import run_brain_chemotaxis as rc  # noqa: PLC0415

    g, b, seed, bearing = job
    row = rc.run_one((seed, bearing, _params(g, b)))
    t = row["turns"]
    return {"g": g, "b": b, "seed": seed, "bearing": bearing, "turns": len(t),
            "turns_per_min": len(t) / (DURATION_S / 60.0),
            "improving": sum(1 for x in t if x["bearing_improved"]),
            "ni1s": row["navigation_index_1s"], "cast_spikes": row["cast_spikes"], "path_1s_um": row["path_1s_um"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=R / "mujoco_v1/calib_cast_gate_v20.json")
    args = parser.parse_args(argv)
    jobs = []
    for g in GATES:
        for b in BIASES:
            jobs.append((g, b, 0, None))
            jobs += [(g, b, s, x) for s in (0, 1) for x in (90.0, 270.0)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        rows = list(pool.map(run, jobs))
    table = {}
    for g in GATES:
        for b in BIASES:
            rs = [r for r in rows if r["g"] == g and r["b"] == b]
            none = [r for r in rs if r["bearing"] is None][0]
            grad = [r for r in rs if r["bearing"] is not None]
            n_turns = sum(r["turns"] for r in grad)
            v = {
                "no_odor_turns_per_min": none["turns_per_min"],
                "no_odor_cast_spikes": none["cast_spikes"],
                "ni1s_mean": float(np.mean([r["ni1s"] for r in grad])),
                "improving_frac": (sum(r["improving"] for r in grad) / n_turns) if n_turns else None,
                "gradient_turns": n_turns,
            }
            v["T1"] = 2.4 <= v["no_odor_turns_per_min"] <= 4.75
            v["T2"] = v["ni1s_mean"] > 0.15
            v["T3"] = v["improving_frac"] is not None and v["improving_frac"] >= 0.6
            v["eligible"] = v["T1"] and v["T2"] and v["T3"]
            table[(g, b)] = v
            print("g %.1e b %.0e  no-odor %.2f /min  NI %.3f  improving %s (%d turns)%s" % (
                g, b, v["no_odor_turns_per_min"], v["ni1s_mean"],
                "%.2f" % v["improving_frac"] if v["improving_frac"] is not None else "-", n_turns,
                "  ELIGIBLE" if v["eligible"] else ""))
    eligible = sorted((k for k, v in table.items() if v["eligible"]), key=lambda k: (k[1], k[0]))
    pick = eligible[0] if eligible else None
    print("pick", pick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"table": {"g=%g b=%g" % k: v for k, v in table.items()},
                                    "pick": list(pick) if pick else None, "runs": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
