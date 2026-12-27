"""Read the frozen second-slot reward matrices with the original fixed 150 Hz probes."""
import hashlib
import json
import os
from statistics import mean

import numpy as np

from probe_memory_transfer import contrast, read_snapshot
from run_track_b import ROOT, learned, research_baseline, setup


def reciprocal(trials):
    report = {}
    for name, sign in (("valence", 1), ("PDM-DN", -1)):
        a = contrast(trials["A"], name, sign)
        b = contrast(trials["B"], name, -sign)
        delta = [(x - y) / 2 for x, y in zip(a["delta"], b["delta"], strict=True)]
        count = sum(sign * v > 0 for v in delta)
        combined = dict(delta=delta, expected=count, mean=mean(delta),
                        passed=count >= 5 and sign * mean(delta) > 0)
        report[name] = dict(A=a, B=b, combined=combined)
    return report


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    src = ROOT / "reward_order98"
    if json.loads((src / "report.json").read_text())["fit_sha256"] != ref["fit_sha256"]:
        raise ValueError("Unmatched trained network")
    raw = (src / "trials.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "17efe474e498a05580fc09040c747bad8983cda10fee96047ec3f8764b541885":
        raise ValueError("Unexpected second-slot training record")
    trained = {(r["seed"], r["group"]): r for r in map(json.loads, raw.splitlines())}
    old = {}
    for odor, directory in (("A", "memory_square98"), ("B", "memory_square_b98")):
        old[odor] = list(map(json.loads, (ROOT / directory / "paired.jsonl").read_text().splitlines()))
    first = reciprocal(old)
    setup(ref["fit"], ref["parameters"])
    ctx = learned._C["ctx"]
    s = learned.cond._S
    groups = {"app": s["mbon"][s["app_local"]], "av": s["mbon"][s["av_local"]],
              "PDM-DN": ctx.groups["PDM-DN"], "kc": s["kc"]}
    trials = {"A": [], "B": []}
    dest = ROOT / "reward_order_response98"
    dest.mkdir(exist_ok=False)
    with (dest / "probes.jsonl").open("x") as stream:
        for (seed, group), row in sorted(trained.items()):
            state = learned.cond.Plasticity(s["kc"], s["mbon"], s["dan"], s["modulation"], learn=False)
            stripped = state.attach(ctx.network(seed))
            path = src / f"{seed}-{group}.npz"
            with np.load(path) as z:
                np.testing.assert_array_equal(state.km_initial, z["naive"])
                state.km[:] = z["trained"]
                net = state.bake(stripped)
                np.testing.assert_array_equal(net.weights[s["kc"]][:, s["mbon"]].toarray(), z["trained"])
            dep = 1. - state.km.sum(axis=0) / np.maximum(state.km_initial.sum(axis=0), 1e-12)
            if float(dep[s["av_local"]].mean()) != row["second_slot_raw"]:
                raise ValueError("Training matrix disagrees with stored depression")
            for odor in "AB":
                r = read_snapshot(seed, group, "paired", ref["parameters"], groups, net, square=True, odor=odor)
                trials[odor].append(r)
                print(json.dumps(dict(odor=odor, matrix_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **r)),
                      file=stream, flush=True)
            print(seed, group, flush=True)
    report = dict(first=first, second=reciprocal(trials))
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    print(report["second"])


if __name__ == "__main__":
    main()
