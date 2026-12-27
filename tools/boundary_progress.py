"""Partition change of projected progress without reclassifying official cycles."""
from score_boundary_crawl import audit, DEST, d, np, json


def partition(center, heading, ticks):
    if center.shape != (12000,2) or heading.shape!=(12000,) or not len(ticks):
        raise ValueError("expected 120 seconds and at least one A5 event")
    if not (np.diff(ticks)>0).all() or ticks[0]<0 or ticks[-1]>=120000:
        raise ValueError("invalid A5 times")
    radians = np.deg2rad(heading[:-1].astype(float))
    axis = np.column_stack((np.cos(radians),np.sin(radians)))
    projected = (np.diff(center.astype(float),axis=0)*axis).sum(axis=1)
    times = np.arange(len(projected))*10
    labels = np.zeros(len(times),int)
    for a,b in zip(ticks,ticks[1:]):
        labels[(times>=a)&(times<b)] = 2 if b-a>6120 else 1
    out = {}
    for i,name in enumerate(("edges","short","long")):
        mask = labels==i
        out[name] = dict(seconds=mask.sum().item()/100, um=float(projected[mask].sum()))
    np.testing.assert_allclose(sum(x["um"] for x in out.values()), projected.sum(), atol=1e-8)
    out["long_gaps"] = int((np.diff(ticks)>6120).sum())
    out["speed"] = float(projected.sum()/119.99)
    return out


def read(folder, s):
    with np.load(folder/f"seed{s}.npz") as z:
        return partition(z["center_um"],z["heading_deg"],z["spikes_A5"]),z["casts"]


if __name__ == "__main__":
    rows = []
    base = {r["seed"]:r for r in json.loads(d.STEP.read_text())["runs"]}
    for s in range(6):
        candidate = audit(DEST,s)
        a,ca = read(d.STEP.with_suffix(""),s)
        b,cb = read(DEST,s)
        np.testing.assert_array_equal(ca,cb)
        delta = {name:(b[name]["um"]-a[name]["um"])/119.99 for name in ("edges","short","long")}
        np.testing.assert_allclose(sum(delta.values()), b["speed"]-a["speed"],atol=1e-9)
        exact = candidate["full_motion"]["signed_speed_um_s"]-base[s]["full_motion"]["signed_speed_um_s"]
        rows.append(dict(seed=s, baseline=a, candidate=b, delta=delta, exact=exact))
        print(s,a["long_gaps"],b["long_gaps"],delta,exact)
    (DEST/"progress.json").write_text(json.dumps(rows,indent=2))
