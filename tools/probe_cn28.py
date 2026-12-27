"""Serial open-loop square-odor screen of the anatomically identified CN-28 pair."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import numpy as np
import track_d_controls as d
from export_mobile_brain import export_graph
from probe_memory_cuts import cut

SRC = ("16223537", "8980589", "16846805", "18028397")
DST = ("10411574", "17379420")
EDGES = [(SRC[i], DST[j]) for i, j in ((0,0), (1,1), (2,0), (2,1), (3,0))]
DEST = d.STEP.parent/"cn28_square98"


def reciprocal(values):
    if set(values) != {(g, o) for g in ("A+", "B+") for o in "AB"}:
        raise ValueError("incomplete reciprocal trial")
    return mean(abs((values["A+", "A"][i] - values["B+", "A"][i]
                     + values["B+", "B"][i] - values["A+", "B"][i])/2) for i in range(2))


def positive(values):
    return len(values) == 6 and sum(x > 0 for x in values) >= 5 and mean(values) > 0


def probe(net, ctx, seed, ids):
    stepper = d.BrainStepper(net, seed=seed, background_hz=ctx.background_hz,
                             background_weight_mv=ctx.background_mv)
    delay_ms = stepper.delay*stepper.params.dt_ms
    cells = [net.index[k] for k in (*SRC, *DST)]
    edge_ids = [(net.index[a], net.index[b]) for a, b in EDGES]
    rates = {int(i): 150. for i in ids}
    bins, delivered = [], []
    carry = np.zeros(len(net.skids), dtype=np.int64)
    for t in range(4):
        stim = rates if t in (1, 2) else {}
        early = stepper.advance(1000.-delay_ms, stim)
        late = stepper.advance(delay_ms, stim)
        bins.append((early+late)[cells].tolist())
        delivered.append([float((carry[i]+early[i])*net.weights[i, j]) for i, j in edge_ids])
        carry = late
    if stepper.step != 40000:
        raise ValueError("probe clock")
    response = (np.mean(bins[1:3], axis=0) - bins[0]).tolist()
    return dict(bins_hz=bins, edge_input_mv=delivered, response_hz=response)


def test_groups(nets, ctx, state, seed):
    probes = {group: {odor: probe(net, ctx, seed, state["odor_"+odor.lower()]) for odor in "AB"}
              for group, net in nets.items()}
    score = reciprocal({(g, o): r["response_hz"][-2:] for g, byodor in probes.items()
                        for o, r in byodor.items()})
    return dict(probes=probes, score=score)


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    state = d.cond._S
    DEST.mkdir()
    (DEST/"protocol.json").write_text(json.dumps(dict(cells=SRC+DST, edges=EDGES,
        step98=d.digest(d.STEP), fit=d.digest(d.ROOT/ref["fit"]), eta=d.ETA, threshold=d.THRESHOLD)))
    paired, scores = {}, {k: [] for k in d.MEMORY_CONDITIONS}
    with TemporaryDirectory() as tmp, (DEST/"trials.jsonl").open("x") as out:
        path = Path(tmp)/"brain.olb"
        for seed in range(6):
            base = ctx.network(seed)
            for kind in d.MEMORY_CONDITIONS:
                old = json.loads((d.STEP.parent/f"equal_memory98/intact/{kind}/{seed}.json").read_text())
                nets, weights = {}, {}
                for group in ("A+", "B+"):
                    net, change = d.train_memory(base, ctx, state, seed, group, kind)
                    export_graph(path, net, ctx.background_hz, ctx.background_mv, seed)
                    sha = d.digest(path)
                    hashes = [t["graph"] for t in old["trials"] if t["group"] == group]
                    if hashes != [sha]*4 or old["changed_weights"][group] != change:
                        raise ValueError("training does not match archive")
                    diff = (net.weights-base.weights)[state["kc"]][:, base.ids(SRC)].toarray()
                    weights[group] = dict(graph=sha, changed=change,
                                          changed_kc=np.count_nonzero(diff, axis=0).tolist(),
                                          delta_mv=diff.sum(axis=0).tolist())
                    nets[group] = net
                if kind == "paired":
                    paired[seed] = nets
                result = test_groups(nets, ctx, state, seed)
                if kind == "learning_off" and (result["probes"]["A+"] != result["probes"]["B+"]
                        or any(w["changed"] for w in weights.values())):
                    raise ValueError("off-group divergence")
                scores[kind].append(result["score"])
                print(json.dumps(dict(seed=seed, condition=kind, weights=weights, **result)), file=out, flush=True)
                print(seed, kind, result["score"], flush=True)
    gap = [p-u for p, u in zip(scores["paired"], scores["unpaired"])]
    report = dict(scores=scores, gap=gap, passed=positive(gap), cut_run=False)
    if report["passed"]:
        lesion = []
        with (DEST/"cuts.jsonl").open("x") as out:
            for seed, nets in paired.items():
                result = test_groups({g: cut(net, EDGES) for g, net in nets.items()}, ctx, state, seed)
                print(json.dumps(dict(seed=seed, **result)), file=out, flush=True)
                lesion.append(result["score"])
        reduction = [p-l for p, l in zip(scores["paired"], lesion)]
        report.update(cut_run=True, lesion=lesion, reduction=reduction, cut_passed=positive(reduction))
    (DEST/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
