"""Prespecified post-offset comparisons with matched uniform-field traces."""
import json
import numpy as np
from probe_long_offset import DEST, SOURCE


def stats(delta):
    return dict(delta=delta.tolist(),mean=float(delta.mean()),positive=int((delta>0).sum()),
                negative=int((delta<0).sum()))


def audit():
    data={}
    for seed in range(6):
        for slot in (1,2):
            for group in ("A+","B+"):
                with np.load(DEST/f"{seed}-{slot}-{group}.npz") as z:
                    spikes=z["counts"][:,z["names"].tolist().index("PDM-DN")]
                    c=z["events"][:,:2].sum(1,dtype=np.int64)
                    b=z["blank_cast"][:,:2].sum(1,dtype=np.int64)
                    data[seed,slot,group]=np.stack([c,b,spikes,z["blank_pdm"]])
    x=np.array([[[data[i,3-s,"B+"],data[i,s,"A+"]] for s in (1,2)] for i in range(6)])
    assert not x[:,:,:,0,2000:3000].any()
    def contrast(a):
        return stats((a[:,:,0]-a[:,:,1]).mean(1))
    result={}
    for start,stop in ((3000,4000),(4000,13000),(3000,13000)):
        c,b,p,q=np.moveaxis(x[...,start:stop],3,0)
        def waits(a):
            return np.where(a.any(-1),(a>0).argmax(-1),stop-start)
        row={}
        for name,a in (("raw",c),("uniform",b)):
            row[name]=dict(total=a.sum((0,1,3)).tolist(),active=a.any(-1).sum((0,1)).tolist(),
                           counts=contrast(a.sum(-1)),wait=contrast(waits(a)),
                           waits_ms=waits(a).tolist(),counts_by_pair=a.sum(-1).tolist())
        row["net"]=dict(counts=contrast((c-b).sum(-1)),wait=contrast(waits(c)-waits(b)),
                        pdm_hz=contrast((p-q).sum(-1)*500/(stop-start)),
                        pdm_wait=contrast(waits(p)-waits(q)))
        row["cast_timing_different"]=int((c[:,:,0]!=c[:,:,1]).any(-1).sum())
        result[f"{start}-{stop}"]=row
    old=json.loads((SOURCE/"offset.json").read_text())["triangle_B_3"]
    first=result["3000-4000"]
    assert first["raw"]["total"]==old["cast_counts"]
    np.testing.assert_array_equal(first["net"]["pdm_wait"]["delta"],old["wait_ms"]["delta"])
    return result


if __name__=="__main__":
    out=audit()
    (DEST/"report.json").write_text(json.dumps(out,indent=2))
    for k,r in out.items():
        print(k,r["raw"]["total"],r["raw"]["active"],r["uniform"]["total"],r["uniform"]["active"],
              r["raw"]["counts"],r["raw"]["wait"],r["net"],r["cast_timing_different"])
