"""One-ms identified-cell readouts, frozen second-slot training, no physical simulation."""
import hashlib
import json
import os
from statistics import median
from types import SimpleNamespace

import numpy as np

from probe_memory_transfer import intensity
from run_track_b import ROOT, learned, research_baseline, setup

DEST = ROOT / "dn_timing98"
BRIDGES = ("descending:MDN", "premotor:A27h:A6", "descending:SEZ-DN1")
OUTPUTS = ("MDN", "forward", "PDM-DN", "left", "right")


def first(x, offset=0):
    pos = np.flatnonzero(x)
    return int(pos[0]) + offset if len(pos) else None


def compare(a, b):
    if a.shape != b.shape or len(a) != 4000:
        raise ValueError("Expected four seconds of paired cell counts")
    diff = a.astype(np.int64) - b.astype(np.int64)
    cells = diff[1000:3000]
    summed = cells.sum(axis=1).reshape(2, 1000)
    seconds = summed.sum(axis=1)
    return dict(first_ms=first(np.any(diff, axis=1)), first_sum_all_ms=first(diff.sum(axis=1)),
                first_cell_ms=first(np.any(cells, axis=1), 1000), first_sum_ms=first(summed, 1000),
                first_per_cell_ms=[first(col, 1000) for col in cells.T],
                first_per_cell_all_ms=[first(col) for col in diff.T],
                cancelled=((seconds == 0) & np.any(summed, axis=1)).tolist(),
                l1=[int(np.abs(x).sum()) for x in (cells, summed, seconds)])


def record(seed, network, params, receptors, ids):
    ctx = learned._C["ctx"]
    loop = learned.nav.BrainLoop(ctx, seed, learned._C["steer"], params["orn_max_hz"], BRIDGES,
                                 params["transducer_hz"], params["transducer_kw"])
    loop.brain = learned.BrainStepper(network, seed=seed, background_hz=ctx.background_hz,
                                     background_weight_mv=ctx.background_mv)
    loop.left_orn, loop.right_orn = receptors
    counts = np.empty((4000, len(network.skids)), dtype=np.int16)
    delivered = np.zeros((4000, len(OUTPUTS)), dtype=np.int32)
    before = loop.brain.total_counts.copy()
    for t in range(4000):
        level = intensity(t)
        out = loop.descending(t * .001, .001, SimpleNamespace(left_intensity=level, right_intensity=level))
        steering = loop.steering()
        delivered[t] = [*(out.get(k, 0) for k in BRIDGES), steering["left"], steering["right"]]
        if out.get(BRIDGES[-1], 0) != steering.get("gate", 0):
            raise ValueError("PDM copies disagree")
        counts[t] = loop.brain.total_counts - before
        before[:] = loop.brain.total_counts
    raw = {k: counts[:, idx] for k, idx in ids.items()}
    sums = np.column_stack([raw[k].sum(axis=1) for k in OUTPUTS])
    np.testing.assert_array_equal(delivered[1:], sums[:-1])
    np.testing.assert_array_equal(delivered[0], np.zeros(len(OUTPUTS)))
    return raw, sums, delivered


def summary(records):
    report = {}
    for key in records[0]["groups"]:
        group = [r["groups"][key] for r in records]
        totals = np.sum([g["l1"] for g in group], axis=0).tolist()
        times = [g["first_sum_ms"] - 1000 for g in group if g["first_sum_ms"] is not None]
        cancels = {o: sum(any(r["groups"][key]["cancelled"]) for r in records if r["odor"] == o) for o in "AB"}
        report[key] = dict(l1=totals, cancelled=cancels, pre=sum(g["first_ms"] is not None and g["first_ms"] < 1000 for g in group),
                           first_sum_latency_ms=median(times) if times else None,
                           cells_differ=sum(g["first_cell_ms"] is not None for g in group),
                           sums_differ=len(times),
                           spatial_loss=1 - totals[1] / totals[0] if totals[0] else None,
                           temporal_loss=1 - totals[2] / totals[1] if totals[1] else None)
    return report


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    ctx, cond = learned._C["ctx"], learned.cond
    s = cond._S
    ids = dict(MBON=s["mbon"], app=s["mbon"][s["app_local"]], av=s["mbon"][s["av_local"]],
               MDN=ctx.groups["MDN"], forward=ctx.groups["dVNC_to_A8_A9"], **learned._C["steer"])
    ids["PDM-DN"] = ctx.groups["PDM-DN"]
    old = {(r["seed"], r["group"], r["odor"]): r["bins_hz"] for r in map(
        json.loads, (ROOT / "pdm_slope98/second.jsonl").read_text().splitlines())}
    kc = {(r["seed"], r["group"], r["odor"]): r["spikes"] for r in map(
        json.loads, (ROOT / "kc_overlap98/trials.jsonl").read_text().splitlines()) if r["kind"] == "triangle"}
    hashes = {(r["seed"], r["group"]): r["matrix_sha256"] for r in map(
        json.loads, (ROOT / "reward_order_response98/probes.jsonl").read_text().splitlines())}
    sides = json.loads((ROOT / "pdm_slope98/report.json").read_text())["receptors"]
    DEST.mkdir(exist_ok=False)
    metadata = dict(output_order=OUTPUTS, groups={k: dict(indices=idx.tolist(), skids=[ctx.state["base"].skids[i] for i in idx])
                                                for k, idx in ids.items()}, receptors=sides)
    (DEST / "groups.json").write_text(json.dumps(metadata, indent=2))
    pairs = []
    for seed in range(6):
        data = {}
        for group in ("A+", "B+"):
            file = ROOT / "reward_order98" / f"{seed}-{group}.npz"
            if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[seed, group]:
                raise ValueError("Training matrix mismatch")
            plastic = cond.Plasticity(s["kc"], s["mbon"], s["dan"], s["modulation"], learn=False)
            stripped = plastic.attach(ctx.network(seed))
            with np.load(file) as z:
                np.testing.assert_array_equal(plastic.km_initial, z["naive"])
                plastic.km[:] = z["trained"]
            frozen = plastic.bake(stripped)
            np.testing.assert_array_equal(frozen.weights[s["kc"]][:, s["mbon"]].toarray(), plastic.km)
            for odor in "AB":
                receptors = tuple(np.asarray(v, dtype=np.int64) for v in sides[odor])
                extra = dict(orn_left=receptors[0], orn_right=receptors[1], kc=s["kc"])
                raw, sums, delivered = record(seed, frozen, ref["parameters"], receptors, {**ids, **extra})
                for i, segment in enumerate(old[seed, group, odor]):
                    for k, expected in segment.items():
                        if raw[k][i*1000:(i+1)*1000].sum(axis=0).mean() != expected:
                            raise ValueError("Inconsistent prior probe")
                np.testing.assert_array_equal(raw["kc"][1000:3000].sum(axis=0), kc[seed, group, odor])
                data[group, odor] = {k: raw[k] for k in ids}
                np.savez_compressed(DEST / f"{seed}-{group}-{odor}.npz", **data[group, odor],
                                    sums=sums, delivered=delivered)
        for odor in "AB":
            pairs.append(dict(seed=seed, odor=odor, groups={k: compare(data["A+", odor][k], data["B+", odor][k]) for k in ids}))
        print(seed, flush=True)
    report = summary(pairs)
    passed = all(n >= 5 for n in report["PDM-DN"]["cancelled"].values())
    (DEST / "report.json").write_text(json.dumps(dict(summary=report, passed=passed, pairs=pairs), indent=2))
    print(report)


if __name__ == "__main__":
    main()
