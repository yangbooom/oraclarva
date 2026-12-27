"""Rebuild the boundary weights and check each saved paired movement trajectory."""
import argparse
from pathlib import Path
import tempfile

from boundary_movement import (DEST, SOURCE, ORDERS, ARMS, ix, graph_for, components, paired,
                               stats, np, json, export_graph)
from boundary_touch import context, DEFAULT, A08, PAIR
from oraclarva.brain_sim import BrainNetwork
from scipy import sparse


def reconstruct(ctx, edges, seed, source):
    base = ix.restore(source, ctx.network(seed), seed)
    matrix = sparse.block_diag([base.weights, sparse.csr_matrix((6,6))], format="lil")
    names = base.skids+list(A08+PAIR)+["cutL","cutR"]
    ids = {k:i for i,k in enumerate(names)}
    for edge in edges:
        a,b = edge["pre"],edge["post"]
        if b not in PAIR+A08 or a not in ids:
            continue
        i,j = ids[a], ids[b]
        if i >= 3066 and not (a in A08 and b in PAIR):
            continue
        gain = base.signs[i]*ctx.scale[i] if i<3066 else 1.
        matrix[i,j] += gain*ctx.fit.W_BASE*sum(edge["contacts_by_confidence"])
    matrix[:3066,3070:] = matrix[:3066,3068:3070]
    return BrainNetwork(names,np.r_[base.signs,1,1,-1,-1,-1,-1],matrix.tocsr())


def verify_trace(x, low):
    if x.shape != (20000,46) or not np.isfinite(x).all() or not np.isin(x[:,39:],[0,1]).all():
        raise ValueError("bad trajectory or event")
    if not -.075 <= low <= -.065:
        raise ValueError("invalid conductance minimum")
    center = components(x)["center"]
    np.testing.assert_allclose(center, np.mean(x[-1,1:39:3])*1e6, atol=1e-9, rtol=0)
    return center


def verify(partial=False):
    ctx,_ = context(DEFAULT)
    edges = json.loads(ctx.fit.COMPILED.read_text())["edges"]
    values = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"rebuild.olb"
        for s in range(6):
            records = json.loads((SOURCE/f"{s}.json").read_text())
            for o in ORDERS:
                for a in ARMS:
                    source = graph_for(s,o,a)
                    expected = None
                    for k in (-1,1):
                        name = f"{s}-{o}-{a}-{k}.npz"
                        if partial and not (DEST/name).exists():
                            continue
                        if expected is None:
                            net = reconstruct(ctx,edges,s,source)
                            export_graph(path,net,np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,s)
                            expected = ix.base.digest(path)
                        ref, = [r for r in records if (r["order"],r["arm"],r["sign"])==(o,a,k)]
                        with np.load(DEST/name) as z:
                            assert z["channels"].item()==ref["channels"]
                            assert z["source"].item()==ref["graph"]==ix.base.digest(source)
                            assert z["graph"].item()==expected and z["gy"].item()==k*5000
                            values[s,o,a,k] = verify_trace(z["trace"],float(z["low"]))
    print("verified",len(values))
    if partial:
        return
    result = {key:stats(v) for key,v in paired(values).items()}
    assert result == json.loads((DEST/"report.json").read_text())
    (DEST/"verified.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    verify(parser.parse_args().partial)
