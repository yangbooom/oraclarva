"""Cross the bilateral boundary and A27h conductance in matched AB B+ recall."""
import shutil
from boundary_movement import (SOURCE, DEST, graph_for, ix, prepare, clock, isolate, export_graph,
    np, json, build, ThreadPoolExecutor, Path, tempfile, subprocess, components)
from verify_boundary_movement import reconstruct
from boundary_follow import measure, trains

OUT = DEST.parent/"boundary_factorial98"


def setup(root, ctx, edges, s):
    base = root/f"base{s}"
    pair = root/f"pair{s}"
    base.mkdir()
    assert len(list(prepare(base,s)))==8
    graph = graph_for(s,"AB","B+")
    shutil.copyfile(graph, base/"brain.olb")
    shutil.copytree(base,pair)
    p = pair/"axial"
    bridge = pair/"axial.bridge"
    bridge.write_text(clock(bridge.read_text(),p.read_text()))
    p.write_text(isolate(p.read_text()))
    export_graph(pair/"brain.olb",reconstruct(ctx,edges,s,graph),
                 np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,s)
    for k in (-1,1):
        with np.load(DEST/f"{s}-AB-B+-{k}.npz") as z:
            assert z["source"].item()==ix.base.digest(base/"brain.olb")
            assert z["graph"].item()==ix.base.digest(pair/"brain.olb")
            assert z["channels"].item()==ix.base.digest(base/"brain.orn")
    return base,pair


def run(exe, folder, s, k, mode):
    raw = subprocess.check_output([exe,folder,"20000",str(k*ix.base.d.GRADIENT)])
    if mode=="G":
        assert -.075<=np.frombuffer(raw[-8:],np.float64)[0]<=-.065
        raw = raw[:-8]
    x = np.frombuffer(raw,np.float64).reshape(20000,46)
    assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
    with np.load(SOURCE/f"{s}-AB-B+-{k}.npz") as z:
        np.testing.assert_array_equal(x[0],z["trace"][0])
    np.savez_compressed(OUT/f"{s}-{mode}-{k}.npz",trace=x,gy=k*ix.base.d.GRADIENT,
                        graph=ix.base.digest(folder/"brain.olb"),channels=ix.base.digest(folder/"brain.orn"))
    print(s,k,mode,flush=True)


def effects(v):
    if v.shape!=(6,4) or not np.isfinite(v).all():
        raise ValueError("need six complete 2x2 panels")
    result = {}
    for key,cols in (("conductance",[(1,0),(3,2)]),("boundary",[(2,0),(3,1)])):
        diffs = np.column_stack([v[:,i]-v[:,j] for i,j in cols])
        n = int((diffs<0).all(axis=1).sum())
        result[key] = dict(means=diffs.mean(axis=0).tolist(),negative_both=n,
                           supported=bool(n>=5 and (diffs.mean(axis=0)<0).all()))
    return result


def score():
    rows = []
    v = np.zeros((6,4))
    for s in range(6):
        for k in (-1,1):
            name = f"{s}-AB-B+-{k}.npz"
            with np.load(DEST/name) as ref:
                expected = {"G":ref["source"].item(),"P":ref["graph"].item()}
                channels = ref["channels"].item()
                assert ref["gy"].item()==k*ix.base.d.GRADIENT
            for i,(mode,path) in enumerate((("base",SOURCE/name),("G",OUT/f"{s}-G-{k}.npz"),
                                            ("P",OUT/f"{s}-P-{k}.npz"),("PG",DEST/name))):
                with np.load(path) as z:
                    if mode in expected:
                        assert z["graph"].item()==expected[mode]
                        assert z["channels"].item()==channels
                        assert z["gy"].item()==k*ix.base.d.GRADIENT
                    x = z["trace"]
                    assert x.shape==(20000,46) and np.isfinite(x).all()
                    assert np.isin(x[:,39:],[0,1]).all()
                seq = trains(x)
                m = components(x)
                np.testing.assert_allclose(m["center"],x[-1,1:39:3].mean()*1e6,rtol=0,atol=1e-9)
                rows.append(dict(seed=s,sign=k,mode=mode,first=seq[0] if seq else None,
                                 follow=measure(x),**m))
                v[s,i] += k*m["center"]
    report = dict(rows=rows,mirror=v.tolist(),effects=effects(v))
    print(v,report["effects"])
    (OUT/"report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    _,ctx,_ = ix.base.d.load_reference()
    edges = json.loads(ctx.fit.COMPILED.read_text())["edges"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sub = root/"current"
        sub.mkdir()
        current = ix.base.build(sub,driver="pair_current_host",counter=True,thin=True)
        conductance = build(root,driver="research_host",preserve_feedback=True,indexed=True)
        with ThreadPoolExecutor(6) as pool:
            jobs = []
            for s in range(6):
                base,pair = setup(root,ctx,edges,s)
                for k in (-1,1):
                    jobs.extend((pool.submit(run,conductance,base,s,k,"G"),
                                 pool.submit(run,current,pair,s,k,"P")))
            for j in jobs:
                j.result()
    score()
