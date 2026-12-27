"""Compare activity-weighted KC→MBON depression in two frozen odor readouts."""
import hashlib
import json
import os
from statistics import mean

import numpy as np

from probe_memory_transfer import read_snapshot
from run_track_b import ROOT, learned, research_baseline, setup


def overlap(initial, trained, spikes):
    loss = np.abs(initial - trained)
    changed = loss > 0
    mass = float((np.abs(initial) * spikes[:, None]).sum())
    lost = float((loss * spikes[:, None]).sum())
    return dict(changed=int(changed.sum()), changed_active=int((changed & (spikes[:, None] > 0)).sum()),
                initial_input=mass, lost_input=lost, q=lost / mass if mass else None)


def selectivity(v):
    if set(v) != {(g, o) for g in ("A+", "B+") for o in "AB"}:
        raise ValueError("Expected all reciprocal cells")
    if None in v.values():
        return None
    return ((v["A+", "A"] - v["B+", "A"]) + (v["B+", "B"] - v["A+", "B"])) / 2


def evaluate(rows, channel):
    scores = {}
    for kind in ("square", "triangle"):
        scores[kind] = [selectivity({(r["group"], r["odor"]): r[channel]["q"]
                                    for r in rows if r["kind"] == kind and r["seed"] == seed})
                        for seed in range(6)]
    if any(None in v for v in scores.values()):
        return dict(scores=scores, passed=None)
    scores["difference"] = [a - b for a, b in zip(scores["square"], scores["triangle"], strict=True)]
    stats = {k: dict(mean=mean(v), positive=sum(x > 0 for x in v)) for k, v in scores.items()}
    passed = all(stats[k]["positive"] >= 5 and stats[k]["mean"] > 0 for k in ("square", "difference"))
    return dict(scores=scores, stats=stats, passed=passed)


def main(*, matched_gain=None):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    ctx, cond = learned._C["ctx"], learned.cond
    s = cond._S
    prior = {}
    for kind, file in (("square", "reward_order_response98/probes.jsonl"), ("triangle", "pdm_slope98/second.jsonl")):
        for r in map(json.loads, (ROOT / file).read_text().splitlines()):
            prior[kind, r["seed"], r["group"], r["odor"]] = r
    if len(prior) != 48:
        raise ValueError("Expected 48 previous readouts")
    sides = json.loads((ROOT / "pdm_slope98/report.json").read_text())["receptors"]
    for odor, pair in sides.items():
        if sorted(pair[0] + pair[1]) != sorted(s["odor_" + odor.lower()]):
            raise ValueError("ORN identity mismatch")
    dest = ROOT / ("kc_overlap98" if matched_gain is None else "equal_dose98")
    if matched_gain is not None:
        ref["parameters"]["transducer_hz"] = matched_gain
    dest.mkdir(exist_ok=False)
    rows = []
    with (dest / "trials.jsonl").open("x") as out:
        for seed in range(6):
            for group in ("A+", "B+"):
                file = ROOT / "reward_order98" / f"{seed}-{group}.npz"
                sha = hashlib.sha256(file.read_bytes()).hexdigest()
                plastic = cond.Plasticity(s["kc"], s["mbon"], s["dan"], s["modulation"], learn=False)
                stripped = plastic.attach(ctx.network(seed))
                with np.load(file) as z:
                    np.testing.assert_array_equal(plastic.km_initial, z["naive"])
                    plastic.km[:] = z["trained"]
                frozen = plastic.bake(stripped)
                np.testing.assert_array_equal(frozen.weights[s["kc"]][:, s["mbon"]].toarray(), plastic.km)
                for odor in "AB":
                    if sha != prior["square", seed, group, odor]["matrix_sha256"]:
                        raise ValueError("Weight mismatch")
                    for kind in (("square", "triangle") if matched_gain is None else ("triangle",)):
                        square = kind == "square"
                        ids = tuple(np.asarray(x, dtype=np.int64) for x in sides[odor])
                        groups = dict(app=s["mbon"][s["app_local"]], av=s["mbon"][s["av_local"]],
                                      kc=s["kc"], orn_left=ids[0], orn_right=ids[1])
                        groups["PDM-DN"] = ctx.groups["PDM-DN"]
                        counts = np.zeros(len(s["kc"]), dtype=np.int64)
                        row = read_snapshot(seed, group, "paired", ref["parameters"], groups, frozen,
                                            square=square, odor=odor, receptors=ids, kc_counts=counts)
                        old = prior[kind, seed, group, odor]["bins_hz"]
                        for a, b in zip(row["bins_hz"], old, strict=True):
                            if matched_gain is None and any(a[key] != value for key, value in b.items()):
                                raise ValueError("Prior group rate mismatch")
                        if len(old) != 4 or not np.isclose(row["kc"], counts.mean() / 2, atol=1e-12, rtol=0):
                            raise ValueError("Wrong count window")
                        r = dict(seed=seed, group=group, odor=odor, kind=kind, spikes=counts.tolist(),
                                 bins_hz=row["bins_hz"], active_kcs=int(np.count_nonzero(counts)), kc_hz=row["kc"])
                        for key, cols in (("av", s["av_local"]), ("all", slice(None))):
                            r[key] = overlap(plastic.km_initial[:, cols], plastic.km[:, cols], counts)
                        print(json.dumps(r), file=out, flush=True)
                        rows.append(r)
            print(seed, len(rows), flush=True)
    if matched_gain is not None:
        return rows
    report = {key: evaluate(rows, key) for key in ("av", "all")}
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    print(report["av"])


if __name__ == "__main__":
    main()
