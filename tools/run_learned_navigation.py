#!/usr/bin/env python3
"""M4: does a learned odor preference change odor-gradient navigation?

Per sign seed, two reciprocal groups are trained in the fitted brain with the
same dopamine-gated KC->MBON plasticity as ``run_l1em_conditioning.py``:

- ``A+``: odor A paired with sugar, odor B alone;
- ``B+``: odor B paired with sugar, odor A alone.

The learned KC->MBON weights are then fixed (``Plasticity.bake``) and the
trained brain drives the body in a linear gradient of odor A only, as in
``run_brain_odor_navigation.py``: odor A's ORNs on each side sample the field at
that side of the head. No reward, valence or heading signal reaches the body.

Each group runs the +y and -y gradient (a mirror pair), and

    toward_A = y(+y gradient) - y(-y gradient)
    M4 score = toward_A[A+] - toward_A[B+]   (> 0: the sugar-paired odor is
               approached more).

Learning parameters and the steering current should be those selected for the
network on train seeds (see ``run_shuffle_control.py``). Outputs go to the
git-ignored data/local/.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import run_brain_odor_navigation as nav  # noqa: E402
import run_l1em_conditioning as cond  # noqa: E402
from oraclarva.brain_body import BrainContext, BrainStepper  # noqa: E402
from oraclarva.steering import PlanarLinearField  # noqa: E402

_C: dict = {}


def _setup(fit_path, bg_hz, bg_mv, eta, da_threshold, odor_a, odor_b, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    cond._setup(fit_path, eta, bg_hz, bg_mv, da_threshold, None, tuple(odor_a), tuple(odor_b))
    fit = ctx.fit
    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    left = set(base.ids(fit._members(raw, "mw left")).tolist())
    right = set(base.ids(fit._members(raw, "mw right")).tolist())
    a = cond._S["odor_a"]
    _C.update(
        ctx=ctx,
        steer=nav.steering_groups(ctx),
        a_left=np.array([i for i in a if i in left], dtype=np.int64),
        a_right=np.array([i for i in a if i in right], dtype=np.int64),
    )


def run_one(job):
    seed, group, condition, args = job
    ctx = _C["ctx"]
    s = cond._S
    rewarded, other = (s["odor_a"], s["odor_b"]) if group == "A+" else (s["odor_b"], s["odor_a"])
    plasticity, stripped = cond.train(ctx.network(seed), rewarded, other, args.get("training", "paired"), seed)
    return probe(job, plasticity, stripped)


def probe(job, plasticity, stripped):
    """Probe a frozen KC→MBON snapshot in a fresh, matched physical body."""
    seed, group, condition, args = job
    ctx = _C["ctx"]
    s = cond._S
    trained = plasticity.bake(stripped)
    gy = args["gradient"] if condition == "plus_y" else -args["gradient"]
    field = PlanarLinearField(baseline=0.5, gradient_y_per_m=gy)
    larva, bridges = nav.make_larva({**args, "seed": seed}, ("cast:left", "cast:right") if args.get("lesion_cast") else ())
    loop = nav.BrainLoop(ctx, seed, _C["steer"], args["orn_max_hz"], bridges, args.get("transducer_hz"), args.get("transducer_kw"))
    loop.brain = BrainStepper(
        trained, seed=seed, background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv
    )
    loop.left_orn, loop.right_orn = _C["a_left"], _C["a_right"]
    result = larva.run(
        field,
        posterior_touch=False,
        duration_s=args["duration_s"],
        record_trajectory_interval_s=None,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    depression = 1.0 - plasticity.km.sum(axis=0) / np.maximum(plasticity.km_initial.sum(axis=0), 1e-12)
    return {
        "seed": seed,
        "group": group,
        "training": args.get("training", "paired"),
        "pdm_dn_spikes": loop.totals.get("gate", 0),
        "condition": condition,
        "displacement_y_um": float(result.displacement_y_um),
        "forward_displacement_um": round(result.anatomical_forward_displacement_um, 2),
        "steering_dn_spikes_left": loop.totals["left"],
        "steering_dn_spikes_right": loop.totals["right"],
        "appetitive_mbon_input_depression": round(float(depression[s["app_local"]].mean()), 4),
        "aversive_mbon_input_depression": round(float(depression[s["av_local"]].mean()), 4),
    }


def score(rows, seeds):
    by = {(r["seed"], r["group"], r["condition"]): r["displacement_y_um"] for r in rows}
    toward = {g: np.array([by[(s, g, "plus_y")] - by[(s, g, "minus_y")] for s in seeds]) for g in ("A+", "B+")}
    m4 = toward["A+"] - toward["B+"]
    out = {
        "toward_A_um": {g: v.round(1).tolist() for g, v in toward.items()},
        "m4_score_um": m4.round(1).tolist(),
        "m4_score_um_mean": round(float(m4.mean()), 1),
        "m4_positive_seeds": int((m4 > 0).sum()),
        "n": len(seeds),
    }
    try:
        from scipy.stats import wilcoxon  # noqa: PLC0415

        out["wilcoxon_p"] = round(float(wilcoxon(m4).pvalue), 4) if np.any(m4) else 1.0
    except Exception:  # noqa: BLE001
        pass
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    parser.add_argument("--training", choices=("paired", "learning_off", "fictive_punishment", "unpaired"), default="paired")
    parser.add_argument("--eta", type=float, default=2e-3)
    parser.add_argument("--da-threshold", type=float, default=4.0)
    parser.add_argument("--odor-a", nargs="+", default=list(cond.ODOR_A))
    parser.add_argument("--odor-b", nargs="+", default=list(cond.ODOR_B))
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--gradient", type=float, default=5000.0)
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=4e-10)
    parser.add_argument("--forward-current-a", type=float, default=2e-10)
    parser.add_argument("--mdn-current-a", type=float, default=1.5e-10)
    nav.add_body_args(parser)
    parser.add_argument("--lesion-cast", action="store_true", help="silence both cast neurons (needs --cast-body)")
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0, help="scale every synapse onto the PDM-DNs (fitted excitability; 1 = fit as is)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    params = {k: getattr(args, k) for k in ("training", "duration_s", "gradient", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a", "lesion_cast")}
    params.update(nav.body_params(args))
    jobs = [(s, g, c, params) for s in args.seeds for g in ("A+", "B+") for c in ("plus_y", "minus_y")]
    init = (args.fit, args.bg_hz, args.bg_mv, args.eta, args.da_threshold, args.odor_a, args.odor_b, args.pdm_input_gain)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=init) as pool:
        rows = nav.run_jobs(pool, run_one, jobs, args.out)
    report = {
        "fit": args.fit,
        "pdm_input_gain": args.pdm_input_gain,
        "eta": args.eta,
        "da_threshold": args.da_threshold,
        "odor_A": args.odor_a,
        "odor_B": args.odor_b,
        "parameters": params,
        "m4": score(rows, args.seeds),
        "runs": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["m4"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
