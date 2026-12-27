"""Static L1EM contact chains into CN-28. No dynamics or synthetic projections."""
import json
import os
import tarfile

import numpy as np

import track_d_controls as d


def chains(graph, groups, threshold):
    """Count simple layered chains with at least threshold contacts on every leg."""
    if len(set().union(*(set(g) for g in groups))) != sum(map(len, groups)):
        raise ValueError("overlapping or duplicate layer members")
    paths = np.eye(len(groups[0]), dtype=np.int64)
    for a, b in zip(groups, groups[1:]):
        paths = paths @ (graph[a][:, b].toarray() >= threshold).astype(np.int64)
    return paths


def audit():
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    state = d.cond._S
    nets = [ctx.network(s) for s in range(6)]
    n = nets[0]
    if n.skids != state["state"]["base"].skids:
        raise ValueError("mismatched neuron order")
    with tarfile.open(ctx.fit.SNAPSHOT) as arc:
        raw = json.load(arc.extractfile("annotations_for_skeletons.json"))
    metadata = {r["skid"]: r for r in json.loads(ctx.fit.COMPILED.read_text())["neurons"]}

    def group(label):
        return sorted(n.index[k] for k in ctx.fit._members(raw, label) if k in n.index)

    side = [set(group("mw left")), set(group("mw right"))]
    steer = d.crawl.nav.steering_groups(ctx)

    def pair(label):
        ids = group(label)
        if len(ids) != 2 or any(sum(i in which for i in ids) != 1 for which in side):
            raise ValueError("expected bilateral pair")
        return [next(i for i in ids if i in which) for which in side]

    dst = pair("CN-28")
    if set(dst) != set(group("MB2ON-56")) or not set(dst) <= set(group("mw dVNC")):
        raise ValueError("unexpected CN-28 identity")
    if any(i not in steer[k] for i, k in zip(dst, ("left", "right"))):
        raise ValueError("not routed to Step 98")
    kc, dan = state["kc"], state["dan"]
    upn = group("mw uPN")
    result = dict(upn=len(upn), kc=len(kc), cells={}, inputs={})
    for name in ("CN-28", "MBON-c1", "MBON-k1"):
        src = pair(name)
        for i in src:
            k = n.skids[i]
            labels = {raw["annotations"][str(a["id"])] for a in raw["skeletons"][k]}
            result["cells"][k] = dict(name=name, model_signs=[int(x.signs[i]) for x in nets],
                evidence=metadata[k]["sign_evidence"], fitted=bool(i in ctx.state["free_idx"]),
                annotations=sorted(labels.intersection({"mw dVNC not to A1", "lv dVNC to T3+A1",
                    "mw contralateral axon", "mw ipsilateral dendrite", "mw candidate hunch_head-move"})))
        if name == "CN-28":
            continue
        entry = dict(ids=[n.skids[i] for i in src], targets=[n.skids[i] for i in dst],
                     contacts=n.contacts[src][:, dst].toarray().astype(int).tolist(),
                     weight_mv=n.weights[src][:, dst].toarray().tolist(),
                     kc_contacts=n.contacts[kc][:, src].sum(axis=0).A1.astype(int).tolist(),
                     dan_contacts=n.contacts[dan][:, src].sum(axis=0).A1.astype(int).tolist(),
                     chains={})
        for odor in ("odor_a", "odor_b"):
            layers = [state[odor], upn, kc, src, dst]
            entry["chains"][odor] = {t: chains(n.contacts, layers, t).sum(axis=0).tolist()
                                      for t in (1, 3, 5)}
        result["inputs"][name] = entry
    return result


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    print(json.dumps(audit(), indent=2))
