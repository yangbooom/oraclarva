"""Matched triangular odor responses in frozen first- and second-slot reward networks."""
import hashlib
import json
import os
from statistics import mean
import tarfile

import numpy as np

from probe_memory_transfer import read_snapshot
from probe_reward_order import first_slot
from run_track_b import ROOT, learned, research_baseline, setup


def summarize(values, sign):
    expected = sum(v * sign > 0 for v in values)
    return dict(delta=values, mean=mean(values), expected=expected,
                passed=expected >= 5 and sign * mean(values) > 0)


def score(rows):
    bins = {(r["seed"], r["odor"], r["group"]): r["bins_hz"] for r in rows}
    keys = {(s, o, g) for s in range(6) for o in "AB" for g in ("A+", "B+")}
    if len(rows) != len(keys) or set(bins) != keys:
        raise ValueError("Incomplete or duplicate odor history")
    if any(len(b) != 4 or not all(np.isfinite(x["PDM-DN"]) for x in b) for b in bins.values()):
        raise ValueError("Expected four finite one-second bins")

    def delta(s, o, i):
        return bins[s, o, "A+"][i]["PDM-DN"] - bins[s, o, "B+"][i]["PDM-DN"]

    result = {}
    for odor, sign in (("A", 1), ("B", -1)):
        result[odor] = summarize([delta(s, odor, 2) - delta(s, odor, 1) for s in range(6)], sign)
    for phase, i, sign in (("rising", 1, -1), ("falling", 2, 1)):
        result[phase] = summarize([(delta(s, "A", i) - delta(s, "B", i)) / 2 for s in range(6)], sign)
    result["combined"] = summarize([(a - b) / 2 for a, b in zip(result["A"]["delta"], result["B"]["delta"], strict=True)], 1)
    result["opposite_phases"] = all(result[k]["passed"] for k in ("rising", "falling", "combined"))
    return result


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    ctx, cond = learned._C["ctx"], learned.cond
    state = cond._S
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        annotations = json.load(archive.extractfile("annotations_for_skeletons.json"))
    members = [set(ctx.state["base"].ids(ctx.fit._members(annotations, "mw " + side)))
               for side in ("left", "right")]
    sides = {o: tuple(np.array([i for i in state["odor_" + o.lower()] if i in group], dtype=np.int64)
                      for group in members) for o in "AB"}
    if any(len(v) != 3 for pair in sides.values() for v in pair) or len(set(np.concatenate(sides["A"] + sides["B"]))) != 12:
        raise ValueError("Expected disjoint 3+3 ORNs per odor")
    for idx, side in enumerate(("left", "right")):
        np.testing.assert_array_equal(sides["A"][idx], learned._C["a_" + side])
    first = first_slot(ref)
    old = [dict(r, odor="A", source="memory_transfer98") for r in map(
        json.loads, (ROOT / "memory_transfer98/paired.jsonl").read_text().splitlines())]
    if any(r["condition"] != "paired" for r in old):
        raise ValueError("Unexpected archived training condition")
    hashes = {(r["seed"], r["group"]): r["matrix_sha256"] for r in map(
        json.loads, (ROOT / "reward_order_response98/probes.jsonl").read_text().splitlines())}
    dest = ROOT / "pdm_slope98"
    dest.mkdir(exist_ok=False)
    report = {"receptors": {o: [v.tolist() for v in sides[o]] for o in "AB"}}
    for slot in ("first", "second"):
        rows = list(old) if slot == "first" else []
        for seed, group in sorted(first):
            net = ctx.network(seed)
            if slot == "first":
                a, b = state["odor_a"], state["odor_b"]
                x, y = (a, b) if group == "A+" else (b, a)
                plastic, stripped = cond.train(net, x, y, "paired", seed)
                dep = 1. - plastic.km.sum(axis=0) / np.maximum(plastic.km_initial.sum(axis=0), 1e-12)
                if round(float(dep[state["av_local"]].mean()), 4) != first[seed, group]:
                    raise ValueError("Mismatch with original first-slot training")
            else:
                path = ROOT / "reward_order98" / f"{seed}-{group}.npz"
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[seed, group]:
                    raise ValueError("Wrong training matrix")
                plastic = cond.Plasticity(state["kc"], state["mbon"], state["dan"], state["modulation"], learn=False)
                stripped = plastic.attach(net)
                with np.load(path) as data:
                    np.testing.assert_array_equal(plastic.km_initial, data["naive"])
                    plastic.km[:] = data["trained"]
            frozen = plastic.bake(stripped)
            np.testing.assert_array_equal(frozen.weights[state["kc"]][:, state["mbon"]].toarray(), plastic.km)
            for odor in ("B" if slot == "first" else "AB"):
                groups = dict(app=state["mbon"][state["app_local"]], av=state["mbon"][state["av_local"]],
                              orn_left=sides[odor][0], orn_right=sides[odor][1])
                groups["PDM-DN"] = ctx.groups["PDM-DN"]
                row = read_snapshot(seed, group, "paired", ref["parameters"], groups, frozen,
                                    odor=odor, receptors=sides[odor])
                rows.append(dict(row, odor=odor, source=slot))
        report[slot] = score(rows)
        (dest / f"{slot}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(slot, report[slot], flush=True)
    (dest / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
