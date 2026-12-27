"""Summarize only the four prespecified steering candidates."""
import json
import numpy as np
from probe_indexed_steering import SOURCE, DEST, TARGETS


def audit():
    data=[]
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z,np.load(SOURCE/f"{seed}.npz") as ref:
            skids=z["skids"].tolist()
            cells=z["counts"]
            np.testing.assert_array_equal(z["keys"],ref["keys"])
            for i,side in enumerate(("left","right")):
                np.testing.assert_array_equal(cells[:,:,i*46:(i+1)*46].sum(-1),
                                              ref["counts"][:,:,ref["names"].tolist().index(side)])
            data.append({tuple(k):v for k,v in zip(z["keys"].tolist(),
                        cells[:,:,[skids.index(k) for k in TARGETS]].astype(np.int16),strict=True)})
    def paired(mode,odor):
        return np.array([[[d[str(s),"A+",mode,odor],d[str(3-s),"B+",mode,odor]]
                       for s in (1,2)] for d in data])
    blank=paired("blank","A")
    result={}
    for mode in ("square","triangle"):
        for odor in "AB":
            raw=paired(mode,odor)
            np.testing.assert_array_equal(raw[:,:,:,:1000],blank[:,:,:,:1000])
            net=raw-blank
            diff=(net[:,:,0]-net[:,:,1])*(1 if odor=="A" else -1)
            for lo,hi in ((1,3),(1,2),(2,3),(3,4)):
                window=slice(lo*1000,hi*1000)
                d=diff[:,:,window]
                byorder=d.sum(2)/(hi-lo)
                balanced=byorder.mean(1)
                for i,k in enumerate(TARGETS):
                    v=balanced[:,i]
                    active=(d[:,:,:,i]!=0).any(2)
                    values=raw[:,:,:,window,i].sum(3)
                    row=dict(side="left" if skids.index(k)<46 else "right",
                             delta=v.tolist(),mean=float(v.mean()),positive=int((v>0).sum()),
                             negative=int((v<0).sum()),order_delta=byorder[:,:,i].tolist(),
                             nonzero_pairs=int(active.sum()),cancelled=int((active & (byorder[:,:,i]==0)).sum()),
                             spikes=int(values.sum()),active_trials=int((values>0).sum()),
                             blank_spikes=int(blank[:,:,:,window,i].sum()))
                    result.setdefault(f"{mode}_{odor}_{lo}_{hi}",{})[k]=row
    return result


if __name__=="__main__":
    report=audit()
    (DEST/"report.json").write_text(json.dumps(report,indent=2))
    for window,v in report.items():
        print(window,[(k,r["side"],r["mean"],r["positive"],r["negative"],r["spikes"],
                       r["blank_spikes"],r["nonzero_pairs"],r["cancelled"]) for k,r in v.items()]
              if window.endswith("1_3") else [(k,r["mean"],r["positive"],r["negative"]) for k,r in v.items()
                                               if max(r["positive"],r["negative"])>=5])
