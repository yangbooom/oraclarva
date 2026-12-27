"""Static reachability from plastic MBON columns to the Step 98 readout cells.

No spike, body or training simulation. Weights are pre-training mV. The path
product (mV squared) is a ranking statistic, not a network transfer function.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import json
import os

import numpy as np
from scipy.sparse.csgraph import shortest_path

import track_d_controls as controls


def plastic_targets(weights, contacts, kc, mbon, dan):
    columns = np.asarray(mbon)
    active = abs(weights[kc][:, columns]).sum(axis=0).A1 > 0
    modulated = contacts[dan][:, columns].sum(axis=0).A1 > 0
    return np.sort(columns[active & modulated])


def distances(weights, sources):
    graph = weights.copy()
    graph.eliminate_zeros()
    graph.data[:] = 1.  # Measure directed hops only; inhibitory edges also count.
    return shortest_path(graph, directed=True, unweighted=True, indices=np.asarray(sources), method="D")


def summarize_distances(matrix):
    finite = np.isfinite(matrix)
    hops = Counter(map(int, matrix[finite]))
    return dict(reachable_targets=int(finite.any(axis=0).sum()),
                reachable_sources=int(finite.any(axis=1).sum()),
                disconnected_pairs=int((~finite).sum()),
                pairs_by_hops={str(k): hops[k] for k in sorted(hops)})


def reach(weights, sources, targets):
    return summarize_distances(distances(weights, sources)[:, targets])


def short_paths(weights, sources, targets, origin):
    """Simple directed paths. Assign each path to its least certain sign."""
    sources, targets = np.asarray(sources), np.asarray(targets)
    first = weights[sources].tocoo()
    last = weights[:, targets].tocsr()
    direct = weights[sources][:, targets].copy()
    direct.eliminate_zeros()
    by_type = dict(data=0., fit=0., sample=0.)
    relay = defaultdict(float)
    n, signed = 0, 0.
    for a, mid, w in zip(first.row, first.col, first.data):
        src = sources[a]
        if src == mid or w == 0:
            continue
        for j in range(last.indptr[mid], last.indptr[mid + 1]):
            end = targets[last.indices[j]]
            product = float(w * last.data[j])
            if end == mid or end == src or product == 0:
                continue
            kinds = (origin[src], origin[mid])
            key = "sample" if "sample" in kinds else "fit" if "fit" in kinds else "data"
            by_type[key] += abs(product)
            relay[int(mid)] += abs(product)
            signed += product
            n += 1
    best = min(relay, key=lambda i: (-relay[i], i)) if relay else None
    return dict(direct=int(direct.nnz), direct_signed_mv=float(direct.sum()), paths=n,
                absolute_product=sum(by_type.values()), signed_product=signed,
                by_source=by_type, top_relay=best, top_absolute=relay.get(best, 0.))


def cut_readout(net, relay_skid, target_skids):
    """Apply only after baking the frozen trained matrix. Contacts stay anatomical."""
    i = net.index[relay_skid]
    targets = [net.index[t] for t in target_skids]
    if not targets or len(set(targets)) != len(targets) or any(net.weights[i, j] == 0 for j in targets):
        raise ValueError("empty, duplicate or ineffective readout cut")
    weights = net.weights.copy()
    for j in targets:
        weights[i, j] = 0.
    weights.eliminate_zeros()
    return replace(net, weights=weights)


def audit():
    ref, ctx, _ = controls.load_reference()
    controls.cond._setup(controls.ROOT / ref["fit"], controls.ETA, da_threshold=controls.THRESHOLD)
    state = controls.cond._S
    raw = json.loads(ctx.fit.COMPILED.read_text())["neurons"]
    metadata = {r["skid"]: r for r in raw}
    base = ctx.state["base"]
    if base.skids != state["state"]["base"].skids:
        raise ValueError("inconsistent neuron ordering")
    origin = np.array(["data" if metadata[k]["fast_sign"] in (-1, 1) else "sample" for k in base.skids])
    origin[ctx.state["free_idx"]] = "fit"
    groups = {k: ctx.groups[k] for k in controls.GROUPS}
    groups.update(controls.crawl.nav.steering_groups(ctx))
    results = []
    for seed in range(6):
        net = ctx.network(seed)
        weights = net.weights.copy()
        weights.eliminate_zeros()
        sources = plastic_targets(weights, net.contacts, state["kc"], state["mbon"], state["dan"])
        if not len(sources) or any(np.intersect1d(sources, group).size for group in groups.values()):
            raise ValueError("empty or overlapping endpoints")
        kc = weights[state["kc"]][:, sources]
        row = dict(seed=seed, eligible_mbons=len(sources), kc_edges=int(kc.nnz),
                   kc_origins=dict(Counter(origin[state["kc"][np.unique(kc.nonzero()[0])]].tolist())),
                   mbon_origins=dict(Counter(origin[sources].tolist())), groups={})
        masks = {}
        for floor in (0, 1, 5):
            selected = weights.copy()
            selected.data[abs(selected.data) < floor] = 0.
            masks[f"min_{floor}_mv"] = distances(selected, sources)
        for key, allowed in (("data", ("data",)), ("data_fit", ("data", "fit"))):
            selected = weights.multiply(np.isin(origin, allowed)[:, None]).tocsr()
            masks[key] = distances(selected, sources)
        for label, target in groups.items():
            paths = short_paths(weights, sources, target, origin)
            relay = paths["top_relay"]
            if relay is not None:
                links = weights[relay, target].toarray().ravel()
                paths.update(relay_name=ctx.names[relay], relay_skid=base.skids[relay],
                             relay_origin=str(origin[relay]), relay_sign=int(net.signs[relay]),
                             relay_outputs={base.skids[j]: float(v) for j, v in zip(target, links) if v})
            if label == "PDM-DN" and relay is not None:
                paths["relay_inputs"] = {
                    base.skids[i]: dict(name=ctx.names[i], origin=str(origin[i]),
                                         contacts=int(net.contacts[i, relay]), mv=float(weights[i, relay]))
                    for i in sources if weights[i, relay] and i != relay
                }
                pruned = cut_readout(net, base.skids[relay], tuple(paths["relay_outputs"]))
                paths["after_cut"] = short_paths(pruned.weights, sources, target, origin)
                paths["reach_after_cut"] = reach(pruned.weights, sources, target)
            row["groups"][label] = dict(n=len(target), short=paths,
                                         reach={key: summarize_distances(mat[:, target]) for key, mat in masks.items()})
        results.append(row)
    pdm = [r["groups"]["PDM-DN"]["short"] for r in results]
    supported = all(p["paths"] and 2*p["by_source"]["data"] >= p["absolute_product"] for p in pdm)
    return dict(step98_sha256=controls.digest(controls.STEP), fit_sha256=controls.digest(controls.ROOT / ref["fit"]),
                n_kc=len(state["kc"]), n_mbon=len(state["mbon"]), n_dan=len(state["dan"]),
                pdm_data_majority=supported, runs=results)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("set PYTHONHASHSEED=0")
    print(json.dumps(audit(), indent=2))
