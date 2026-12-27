"""Track an acquired neural contrast. This probe does not measure preference in motion."""
import json
import os
from statistics import mean

import numpy as np

from probe_memory_transfer import read_snapshot
from run_memory_stages import stages, cond
from run_track_b import ROOT, learned, research_baseline, setup


def evaluate(scores):
    if len(scores) != 6:
        raise ValueError("Expected six training contrasts")
    result = {}
    for r in scores:
        for k, value in dict(trained=r["trained"], retained=r["retained"],
                             vs_retained=abs(r["retained"])-abs(r["omission"]),
                             vs_rest=abs(r["rest"])-abs(r["omission"]),
                             reacquired=r["retrained"], gain=r["retrained"]-r["omission"]).items():
            result.setdefault(k, []).append(value)
    return {k: dict(mean=mean(v), positive=sum(x>0 for x in v),
                    passed=sum(x>0 for x in v)>=5 and mean(v)>0) for k,v in result.items()}


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Use PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    state = cond._S
    groups = {g:state["mbon"][state[g+"_local"]] for g in ("app", "av")}
    groups["PDM-DN"] = learned._C["ctx"].groups["PDM-DN"]
    kind = "fictive_punishment"
    original = {(r["seed"], r["group"]):r for r in map(json.loads,
                (ROOT/"memory_transfer98"/(kind+".jsonl")).read_text().splitlines())}
    out = ROOT / "neural_stages98"
    out.mkdir(exist_ok=False)
    scores = []
    for seed in range(6):
        net = learned._C["ctx"].network(seed)
        plastic = cond.Plasticity(state["kc"], state["mbon"], state["dan"], state["modulation"], learn=False)
        stripped = plastic.attach(net)
        results = {}
        for group in ("A+", "B+"):
            results[group] = {}
            shared = {}
            for arm in ("omission", "rest"):
                snapshots = dict(stages(net, seed, group, kind, arm))
                np.savez_compressed(out/f"{seed}-{group}-{arm}.npz", **snapshots)
                for phase, matrix in snapshots.items():
                    if phase in ("naive", "trained", "retained"):
                        if arm == "rest":
                            np.testing.assert_array_equal(matrix, shared[phase])
                            continue
                        shared[phase] = matrix
                    if phase == "naive":
                        np.testing.assert_array_equal(matrix, plastic.km_initial)
                        continue
                    name = "rest_retrained" if phase == "retrained" and arm == "rest" else phase
                    plastic.km[:] = matrix
                    row = read_snapshot(seed, group, kind, ref["parameters"], groups, plastic.bake(stripped))
                    if phase == "trained":
                        assert row["valence"] == original[seed,group]["valence"]
                    results[group][name] = row
        score = {k:results["B+"][k]["valence"]-results["A+"][k]["valence"] for k in results["A+"]}
        scores.append(score)
        (out/f"{seed}.json").write_text(json.dumps(dict(score=score, results=results), indent=2))
        print(seed, score, flush=True)
    report = evaluate(scores)
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
