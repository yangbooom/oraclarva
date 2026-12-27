"""Frozen reciprocal and omission learning tested on the bilateral Pair1 body."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from boundary_loop import isolate, extend, export_graph, clock
from matched_replay import SOURCE, prepare
from shared_conductance import build
from verify_matched_movement import ORDERS, ARMS, graph_for, ix, components, paired, stats

DEST = SOURCE.parent/"boundary_movement98"


def run(exe, folder, seed, net, ctx):
    records = json.loads((SOURCE/f"{seed}.json").read_text())
    channels = ix.base.digest(folder/"brain.orn")
    for order in ORDERS:
        for arm in ARMS:
            original = graph_for(seed, order, arm)
            trained = ix.restore(original,ctx.network(seed),seed)
            w = sparse.bmat([[trained.weights,net.weights[:3066,3066:]],
                             [None,net.weights[3066:,3066:]]],format="csr")
            assert (w[:3066,:3066]!=trained.weights).nnz == 0
            export_graph(folder/"brain.olb",replace(net,weights=w),
                         np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,seed)
            graph = ix.base.digest(folder/"brain.olb")
            for k in (-1,1):
                ref, = [r for r in records if (r["order"],r["arm"],r["sign"])==(order,arm,k)]
                assert ref["channels"]==channels and ref["graph"]==ix.base.digest(original)
                name = f"{seed}-{order}-{arm}-{k}.npz"
                path = DEST/name
                if path.exists():
                    with np.load(path) as z:
                        assert z["graph"].item()==graph and z["channels"].item()==channels
                        assert z["trace"].shape==(20000,46) and z["gy"].item()==k*ix.base.d.GRADIENT
                    continue
                raw = subprocess.check_output([exe,folder,"20000",str(k*ix.base.d.GRADIENT)])
                x = np.frombuffer(raw[:-8],np.float64).reshape(20000,46)
                low = float(np.frombuffer(raw[-8:],np.float64)[0])
                assert -.075<=low<=-.065 and np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                with np.load(SOURCE/name) as z:
                    np.testing.assert_array_equal(x[0],z["trace"][0])
                tmp = DEST/("partial-"+name)
                np.savez_compressed(tmp,trace=x,low=low,graph=graph,channels=channels,
                                    source=ref["graph"],gy=k*ix.base.d.GRADIENT)
                tmp.replace(path)
                print(name,components(x)["center"],flush=True)


def summarize():
    values = {}
    for s in range(6):
        for o in ORDERS:
            for a in ARMS:
                for k in (-1,1):
                    with np.load(DEST/f"{s}-{o}-{a}-{k}.npz") as z:
                        assert z["source"].item()==ix.base.digest(graph_for(s,o,a))
                        assert z["gy"].item()==k*ix.base.d.GRADIENT
                        values[s,o,a,k]=components(z["trace"])["center"]
    result = {name:stats(v) for name,v in paired(values).items()}
    print(result)
    (DEST/"report.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds",type=int,nargs="*",choices=range(6))
    parser.add_argument("--score",action="store_true")
    args = parser.parse_args()
    if args.score:
        summarize()
    else:
        assert args.seeds and len(set(args.seeds))==len(args.seeds)
        DEST.mkdir(exist_ok=True)
        _,ctx,_ = ix.base.d.load_reference()
        edges = json.loads(ctx.fit.COMPILED.read_text())["edges"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = build(root,driver="research_host",preserve_feedback=True,pair_boundary=True,indexed=True)
            with ThreadPoolExecutor(len(args.seeds)) as pool:
                jobs = []
                for s in args.seeds:
                    folder = root/f"seed{s}"
                    folder.mkdir()
                    assert len(list(prepare(folder,s)))==8
                    p = folder/"axial"
                    bridge = folder/"axial.bridge"
                    bridge.write_text(clock(bridge.read_text(),p.read_text()))
                    p.write_text(isolate(p.read_text()))
                    jobs.append(pool.submit(run,exe,folder,s,extend(ctx,s,edges),ctx))
                for job in jobs:
                    job.result()
