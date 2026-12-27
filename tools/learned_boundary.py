"""Paired frozen memory readout for two simultaneous Pair1 boundary models."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
from scipy import sparse

from boundary_touch import extend, export_graph, json, np
from matched_replay import DEST as REF, GROUPS, ORDERS, prepare, graph_for, ix
from score_matched_replay import read

DEST = REF.parent/"learned_boundary98"


def graph(ctx, seed, data):
    net = extend(ctx, seed, data["edges"])
    w = net.weights.tolil()
    unknown = {n["skid"] for n in data["neurons"] if n["fast_sign"] is None}
    for i, skid in enumerate(net.skids[:3066]):
        if skid in unknown:
            w[i,3070:3072] = 0
    w[3066:3068,3070:3072] = w[3066:3068,3068:3070]
    w = w.tocsr()
    assert w[:3066,3070:].nnz == 12 and w[:3066,3068:3070].nnz == 53
    assert (w[3066:3068,3070:] != w[3066:3068,3068:3070]).nnz == 0
    return replace(net, weights=w)


def run(exe, folder, s, order, a, k):
    name = f"{s}-{order}-{a}-{k}.npz"
    ref = read(s,order,a,k)
    with np.load(REF/name) as z:
        c = z["concentration"]
    raw = subprocess.check_output([exe, folder, *(folder/f"{order}-{g}.olb" for g in GROUPS)],
                                  input=c.tobytes())
    x = np.frombuffer(raw, np.int64).reshape(20000,2,15)
    np.testing.assert_array_equal(x[:,:,:9], ref)
    assert np.isin(x[:,:,9:], [0,1]).all()
    np.savez_compressed(DEST/name, events=x[:,:,9:].astype(np.uint8))
    print(name, flush=True)


def main():
    DEST.mkdir(exist_ok=True)
    native = ix.base.ROOT/"native"
    _,ctx,_ = ix.base.d.load_reference()
    data = json.loads(ctx.fit.COMPILED.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = root/"probe"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-DORACLARVA_PROBE_COUNTER",
                        "-DORACLARVA_PROBE_THIN","-DORACLARVA_READ_PAIR_PROBES",
                        *(native/f"{k}.cpp" for k in ("lif_core","mobile_brain","mobile_plasticity",
                                                     "mobile_cast","hjk_sensory_replay")),
                        "-o",exe],check=True)
        with ThreadPoolExecutor(2) as pool:
            jobs = []
            for s in range(6):
                folder = root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s))) == 8
                st = ix.learned.cond._S
                with (folder/"mbon.txt").open("w") as f:
                    for group in ("app_local","av_local"):
                        ids = st["mbon"][st[group]]
                        print(len(ids),*ids,file=f)
                net = graph(ctx,s,data)
                for o in ORDERS:
                    for g in GROUPS:
                        trained = ix.restore(graph_for(s,o,g),ctx.network(s),s)
                        w = sparse.bmat([[trained.weights, net.weights[:3066,3066:]],
                                         [None, net.weights[3066:,3066:]]], format="csr")
                        assert (w[:3066,:3066]!=trained.weights).nnz == 0
                        export_graph(folder/f"{o}-{g}.olb",replace(net,weights=w),
                                     np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,s)
                    for a,k in [("blank",0)]+[(g,k) for g in GROUPS for k in (-1,1)]:
                        jobs.append(pool.submit(run,exe,folder,s,o,a,k))
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
