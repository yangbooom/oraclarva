"""Longitudinal KC→MBON weights and independent, frozen physical readouts.

Only synaptic weights persist across the standard conditioning trials.
The fitted brain, input protocol and behavior probe are shared with Track B.
"""
from argparse import ArgumentParser
import json
import os

import numpy as np

import run_learned_navigation as learned
import run_l1em_conditioning as cond
from run_track_b import ROOT, research_baseline, setup


def stages(network, seed, group, training, arm):
    """Yield isolated weight copies. Do not let the probe alter later training."""
    if group not in ("A+", "B+") or training not in ("paired", "fictive_punishment") or arm not in ("omission", "rest"):
        raise ValueError("Unknown group, training protocol or control arm")
    s = cond._S
    x, y = (s["odor_a"], s["odor_b"]) if group == "A+" else (s["odor_b"], s["odor_a"])
    plastic, stripped = cond.train(network, x, y, training, seed)
    yield "naive", plastic.km_initial.copy()
    yield "trained", plastic.km.copy()
    plastic.learn = True
    reinforcer = s["sugar"] if training == "paired" else s["punish"]

    def exposure(trial, duration, stimulus=False, reinforce=False):
        odor = {int(i): 150. for i in x} if stimulus else {}
        extra = []
        if reinforce:
            extra.append(({int(i): 150. for i in reinforcer}, (0., 2000.)))
        if stimulus:
            extra.append(({int(i): 150. for i in y}, (3000., 5000.)))
        cond.simulate(stripped, duration, poisson_inputs=odor, stim_window_ms=(0., 2000.),
                      plasticity=plastic, seed=seed * 100 + trial, extra_inputs=extra, **s["bg"])

    exposure(30, 20000.)
    yield "retained", plastic.km.copy()
    for cycle in range(3):
        exposure(31 + cycle, 6000., stimulus=arm == "omission")
    yield arm, plastic.km.copy()
    for cycle in range(3):
        exposure(34 + cycle, 6000., stimulus=True, reinforce=True)
    yield "retrained", plastic.km.copy()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(6), required=True)
    parser.add_argument("--group", choices=["A+", "B+"], required=True)
    parser.add_argument("--training", choices=["paired", "fictive_punishment"], required=True)
    parser.add_argument("--arm", choices=["omission", "rest"], required=True)
    parser.add_argument("--probe", choices=["naive", "trained", "retained", "omission", "rest", "retrained"])
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    source = json.loads((ROOT / "crawl_v98.json").read_text())
    p = source["parameters"]
    p.pop("trace_dir", None)
    research_baseline.verify_fit(source["fit"])
    if research_baseline.compare(p):
        raise ValueError("Expected Step 98 settings")
    setup(source["fit"], p)
    net = learned._C["ctx"].network(args.seed)
    folder = ROOT / "track_b98_memory" / args.training / args.arm / args.group / str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "weights.npz"
    if args.probe is None:
        weights = dict(stages(net, args.seed, args.group, args.training, args.arm))
        with path.open("xb") as stream:
            np.savez_compressed(stream, **weights)
        return

    s = cond._S
    state = cond.Plasticity(kc_idx=s["kc"], mbon_idx=s["mbon"], dan_idx=s["dan"],
                            modulation=s["modulation"], eta=s["eta"], da_threshold=s["da_threshold"], learn=False)
    stripped = state.attach(net)
    with np.load(path) as weights:
        np.testing.assert_array_equal(weights["naive"], state.km_initial)
        state.km[:] = weights[args.probe]
    settings = dict(p, duration_s=20., gradient=5000., training=args.training)
    rows = [learned.probe((args.seed, args.group, direction, settings), state, stripped)
            for direction in ("plus_y", "minus_y")]
    report = dict(stage=args.probe, arm=args.arm, fit=source["fit"], parameters=settings, runs=rows)
    (folder / f"{args.probe}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
