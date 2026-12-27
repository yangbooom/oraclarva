"""Paired temporal contrasts using integer spikes before division by group sizes."""
import json
import numpy as np
from indexed_cast_time import DEST, SOURCE


def load(seed):
    with np.load(DEST/f"{seed}.npz") as z:
        keys,raw,names,sizes,events=[z[k] for k in ("keys","counts","names","sizes","events")]
    names=names.tolist()
    def channel(name,size):
        i=names.index(name)
        if sizes[i]!=size:
            raise ValueError("Unexpected cell count")
        return raw[:,:,i]
    values=np.stack([3*channel("app",16)-4*channel("av",12),channel("PDM-DN",2),
                     events[:,:,:2].sum(2,dtype=np.int64)],axis=-1)
    return {tuple(k):v for k,v in zip(keys.tolist(),values,strict=True)}


def audit():
    data=[load(i) for i in range(6)]
    old=json.loads((SOURCE/"report.json").read_text())
    output={}
    for mode in ("square","triangle"):
        for odor in "AB":
            def net(d,s,g):
                return d[str(s),g,mode,odor]-d[str(s),g,"blank","A"]
            diff=np.array([[net(d,s,"A+")-net(d,3-s,"B+") for s in (1,2)] for d in data])
            if odor=="B":
                diff=-diff
            result={}
            for start,stop in ((0,1),(1,2),(2,3),(3,4),(1,3)):
                x=diff[:,:,start*1000:stop*1000]
                values=x.sum(2).mean(1)/np.array([48,2,1])/(stop-start)
                expected=values*np.array([1,-1,-1])>0
                row={"simultaneous":int(expected.all(1).sum()),
                     "cast_events":[[int(i),"AB" if slot==0 else "BA",int(t)+start*1000,int(x[i,slot,t,2])]
                                    for i,slot,t in np.argwhere(x[:,:,:,2]!=0)]}
                for k,name in enumerate(("valence","PDM-DN","cast")):
                    active=(x[:,:,:,k]!=0).any(2)
                    cancelled=active & (x[:,:,:,k].sum(2)==0)
                    v=values[:,k]
                    row[name]=dict(delta=v.tolist(),mean=float(v.mean()),expected=int(expected[:,k].sum()),
                                   nonzero_ms_pairs=int(active.sum()),cancelled_pairs=int(cancelled.sum()))
                    if start==1 and stop==3 and k<2:
                        np.testing.assert_allclose(v,old[mode+"_net"][name][odor]["delta"],atol=1e-12,rtol=0)
                result[f"{start}-{stop}"]=row
            output[mode+odor]=result
    output["raw_cast_1_3s"] = {
        mode:[sum(int(v[1000:3000,2].sum()) for k,v in d.items() if k[2]==mode) for d in data]
        for mode in ("blank","square","triangle")}
    return output


if __name__=="__main__":
    result=audit()
    (DEST/"report.json").write_text(json.dumps(result,indent=2))
    for key,r in result.items():
        if key=="raw_cast_1_3s":
            print(r)
            continue
        for window,row in r.items():
            print(key,window,row["simultaneous"],*[tuple(round(row[k][f],3) for f in
                  ("mean","expected","nonzero_ms_pairs","cancelled_pairs")) for k in ("valence","PDM-DN","cast")])
