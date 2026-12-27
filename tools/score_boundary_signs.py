"""Check matched touch and sham Pair1 spike-count contrasts across edge sets."""
from boundary_touch import DEST, np, json


def contrast(x):
    if x.shape != (15000,2,6,2) or not np.isfinite(x).all():
        raise ValueError("invalid boundary trace")
    if x[:,:,:2,0].any():
        raise ValueError("non-silent A08m requires separate mediation analysis")
    np.testing.assert_array_equal(x[:,:,2:4],x[:,:,4:6])
    pair = x[:,:,2:4,0].sum(2)
    return np.array([p[:,0].sum()-p[:,1].sum() for p in (pair[:500],pair[500:])])


if __name__ == "__main__":
    root = DEST.parent/"boundary_signed98"
    rows = []
    for s in range(6):
        with np.load(DEST/f"{s}.npz") as z, np.load(root/f"{s}.npz") as zz:
            a, b = z["trace"], zz["trace"]
        np.testing.assert_array_equal(a[:,:,:2],b[:,:,:2])
        x, y = contrast(a), contrast(b)
        rows.append(dict(seed=s, original=x.tolist(), signed=y.tolist(),
                         same=bool(np.array_equal(np.sign(x),np.sign(y))),
                         different_ticks=int((a[:,:,2:4,0]!=b[:,:,2:4,0]).any((1,2)).sum())))
    result = dict(rows=rows, supported=sum(r["same"] for r in rows)>=5)
    (root/"verified.json").write_text(json.dumps(result,indent=2))
    print(result)
