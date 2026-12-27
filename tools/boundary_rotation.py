"""Split rear-normal centroid motion into translation, rotation and shape."""
from boundary_choice import DEST, SOURCE, ORDERS, ARMS, paired, stats, components, classify, np, json


def split(p, anchor):
    if p.ndim!=3 or p.shape[1:]!=(13,2) or not np.isfinite(p).all():
        raise ValueError("expected finite planar node samples")
    axis = p[:,6]-p[:,12]
    length = np.linalg.norm(axis,axis=1)
    if (length<=1e-9).any():
        raise ValueError("undefined rear axis")
    axis /= length[:,None]
    normal = np.column_stack((-axis[:,1],axis[:,0]))
    frame = np.stack((axis,normal),axis=2)
    if anchor == "tail":
        ref = p[:,12]
    elif anchor == "rear":
        ref = p[:,6:].mean(axis=1)
    else:
        raise ValueError("unknown anchor")
    offset = p.mean(axis=1)-ref
    local = np.einsum("tji,tj->ti",frame,offset)
    rot = np.einsum("tij,tj->ti",np.diff(frame,axis=0),(local[1:]+local[:-1])/2)
    shape = np.einsum("tij,tj->ti",(frame[1:]+frame[:-1])/2,np.diff(local,axis=0))
    terms = np.stack((np.diff(ref,axis=0),rot,shape),axis=1)
    np.testing.assert_allclose(terms.sum(axis=1),np.diff(p.mean(axis=1),axis=0),atol=1e-8,rtol=0)
    return np.einsum("tij,tj->ti",terms,normal[:-1])*normal[:-1,1,None]


def measure(x):
    p = x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    h = classify(x,1)
    start = (h["ms5"] or len(x))-1
    lateral = components(x)["lateral"]
    result = dict(lateral=lateral)
    for name in ("tail","rear"):
        terms = split(p,name)
        before = float(p[0,:,1].mean()+terms[:start].sum())
        np.testing.assert_allclose(before+terms[start:].sum(),lateral,atol=1e-8,rtol=0)
        result[name+"_before"] = before
        for key, v in zip(("translation","rotation","shape"),terms[start:].sum(axis=0),strict=True):
            result[name+"_"+key] = float(v)
    return result


def main():
    values = [{},{}]
    for s in range(6):
        for o in ORDERS:
            for a in ARMS:
                for k in (-1,1):
                    for panel,folder in zip(values,(SOURCE,DEST)):
                        with np.load(folder/f"{s}-{o}-{a}-{k}.npz") as z:
                            panel[s,o,a,k] = measure(z["trace"])
    ref = json.loads((DEST/"choice.json").read_text())
    out = {}
    for key in next(iter(values[0].values())):
        u,v = [paired({i:r[key] for i,r in panel.items()}) for panel in values]
        out[key] = {metric:stats(v[metric]-u[metric]) for metric in ("reciprocal_B","reward_vs_blank")}
        print(key,[(round(r["mean"],3),r["positive"]) for r in out[key].values()])
    for metric, row in out["lateral"].items():
        assert row == ref["lateral"][metric]["change"]
    (DEST/"rotation.json").write_text(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
