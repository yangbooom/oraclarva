"""Project unchanged Step 98 activity to A08m and Pair1, with matched deletion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from export_mobile_brain import context, DEFAULT, export_graph
from oraclarva.brain_sim import BrainNetwork
from touch_sham import cases_for_touch, build

A08 = ("4060628", "6755064")
PAIR = ("5308485", "17350421")
DEST = DEFAULT.parent/"boundary_touch98"


def extend(ctx, seed, edges):
    net = ctx.network(seed)
    n = len(net.skids)
    assert n == 3066 and not set(A08+PAIR).intersection(net.skids)
    targets = {k:n+i for i, k in enumerate(A08+PAIR)}
    w = sparse.lil_matrix((n+6, n+6))
    for e in edges:
        src, dst = e["pre"], e["post"]
        if dst not in targets:
            continue
        j = targets[dst]
        count = sum(e["contacts_by_confidence"])
        if src in net.index:
            i = net.index[src]
            weight = net.signs[i]*ctx.scale[i]*ctx.fit.W_BASE*count
            w[i, j] += weight
            if dst in PAIR:
                w[i, j+2] += weight
        elif src in A08 and dst in PAIR:
            w[targets[src], j] += ctx.fit.W_BASE*count
    np.testing.assert_array_equal(w[n:n+2,n+2:n+4].toarray(), ctx.fit.W_BASE*np.array([[1,2],[2,6]]))
    full = sparse.block_diag([net.weights, sparse.csr_matrix((6, 6))], format="csr")
    # Appended targets never project back into the fitted population.
    full = full + w.tocsr()
    assert full[n:,:n].nnz == 0 and (full[:n,:n] != net.weights).nnz == 0
    return BrainNetwork(net.skids+list(A08+PAIR)+["cutL","cutR"], np.r_[net.signs,1,1,-1,-1,-1,-1], full)


def run(exe, case, path):
    folder, seed, stim, _, _ = case
    buf = subprocess.check_output([exe, folder, path], input=stim)
    x = np.frombuffer(buf, np.float64).reshape(15000, 2, 6, 2)
    assert np.isfinite(x).all() and np.isin(x[...,0], [0,1]).all()
    np.savez_compressed(DEST/f"{seed}.npz", trace=x)
    print(seed, x[...,0].sum(axis=0).tolist(), flush=True)


if __name__ == "__main__":
    ctx, p = context(DEFAULT)
    assert p.get("sign_seed") is None
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signed-pair-only", action="store_true")
    args = parser.parse_args()
    data = json.loads(ctx.fit.COMPILED.read_text())
    edges = data["edges"]
    if args.signed_pair_only:
        brain = set(ctx.state["base"].skids)
        unknown = {n["skid"] for n in data["neurons"] if n["fast_sign"] is None}
        inputs = [e for e in edges if e["post"] in PAIR and e["pre"] in brain]
        keep = [e for e in inputs if e["pre"] not in unknown]
        assert len(keep)==12 and sum(sum(e["contacts_by_confidence"]) for e in keep)==103
        assert len(inputs)==53 and sum(sum(e["contacts_by_confidence"]) for e in inputs)==284
        excluded = brain & unknown
        edges = [e for e in edges if not (e["post"] in PAIR and e["pre"] in excluded)]
        DEST = DEST.parent/"boundary_signed98"
    cases = cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = build(root, driver="boundary_touch")
        with ThreadPoolExecutor(3) as pool:
            jobs = []
            for case in cases:
                seed = case[1]
                path = root/f"{seed}.olb"
                export_graph(path, extend(ctx,seed,edges), np.r_[ctx.background_hz,np.zeros(6)],
                             ctx.background_mv,seed)
                jobs.append(pool.submit(run,exe,case,path))
            for job in jobs:
                job.result()
