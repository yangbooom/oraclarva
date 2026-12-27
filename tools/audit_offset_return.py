"""Compare post-peak and post-offset firing in existing matched 1 ms records."""
import json
import numpy as np
from audit_indexed_cast_time import DEST, load


def latency(a):
    fired=a>0
    return np.where(fired.any(-1),fired.argmax(-1),a.shape[-1])


def summary(delta):
    return dict(delta=delta.tolist(),mean=float(delta.mean()),positive=int((delta>0).sum()),
                negative=int((delta<0).sum()))


def audit():
    trained=[load(i) for i in range(6)]
    naive=[]
    for i in range(6):
        with np.load(DEST.parent/"untrained_pdm98"/f"{i}.npz") as z:
            pdm=z["counts"][:,:,z["names"].tolist().index("PDM-DN")]
            naive.append(dict(zip(map(tuple,z["keys"].tolist()),pdm,strict=True)))
    ref=json.loads((DEST/"report.json").read_text())
    result={}
    for mode in ("square","triangle"):
        for odor in "AB":
            def observations(kind,o):
                return np.array([[[d[str(slot),"A+",kind,o],d[str(3-slot),"B+",kind,o]]
                                  for slot in (1,2)] for d in trained])
            x=observations(mode,odor)
            blank=observations("blank","A")
            if odor=="B":
                x,blank=x[:,:,::-1],blank[:,:,::-1]
            base=np.array([d[mode,odor]-d["blank","A"] for d in naive]).reshape(6,4,1000).sum(-1)/2
            rates=(x[...,1]-blank[...,1]).reshape(6,2,2,4,1000).sum(-1)/2
            def contrast(a):
                return (a[:,:,0]-a[:,:,1]).mean(1)
            for t in (2,3):
                s=slice(t*1000,(t+1)*1000)
                prev=slice((t-1)*1000,t*1000)
                net=rates[...,t]
                rise=net-rates[...,t-1]
                wait=latency(x[...,s,1])
                control=latency(blank[...,s,1])
                cast=x[...,s,2].sum(-1)
                previous=x[...,prev,2].sum(-1)
                np.testing.assert_allclose(contrast(net),ref[mode+odor][f"{t}-{t+1}"]["PDM-DN"]["delta"],atol=1e-12,rtol=0)
                result[f"{mode}_{odor}_{t}"]=dict(
                    net_hz=summary(contrast(net)),change_hz=summary(contrast(rise)),
                    common_change=summary(rise.mean((1,2))),naive_change=summary(base[:,t]-base[:,t-1]),
                    common_net=summary(net.mean((1,2))),naive_net=summary(base[:,t]),
                    wait_ms=summary(contrast(wait-control)),raw_wait_ms=summary(contrast(wait)),
                    no_pdm=int((wait==1000).sum()),no_blank=int((control==1000).sum()),
                    cast_trials=(cast>0).sum((0,1)).tolist(),
                    restart=((previous==0)&(cast>0)).sum((0,1)).tolist(),
                    cast_counts=cast.sum((0,1)).tolist(),blank_cast_counts=blank[...,s,2].sum((0,1,3)).tolist())
    return result


if __name__=="__main__":
    result=audit()
    (DEST/"offset.json").write_text(json.dumps(result,indent=2))
    for k,r in result.items():
        print(k,*(f"{a} {v['mean']:.3f} {v['positive']}/{v['negative']}" if isinstance(v,dict) else str(v)
                   for a,v in r.items()))
