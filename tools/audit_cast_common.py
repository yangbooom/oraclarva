"""Compare common sensory and differential training inputs against measured margins."""
import json

import numpy as np
from scipy.signal import lfilter

from audit_cast_voltage import DEST


def analyze():
    rows=[]
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z:
            data={tuple(k):a for k,a in zip(z["keys"].tolist(),z["values"],strict=True)}
        for slot in (1,2):
            for mode in ("square","triangle"):
                for odor in "AB":
                    def pair(kind):
                        o="A" if kind=="blank" else odor
                        x=np.stack([data[str(slot),"A+",kind,o],data[str(3-slot),"B+",kind,o]])
                        return x if odor=="A" else x[::-1]
                    trial=pair(mode)
                    blank=pair("blank")
                    np.testing.assert_array_equal(trial[:,:1000],blank[:,:1000])
                    def components(a):
                        gate=a[:,:,0,4]
                        np.testing.assert_array_equal(gate,a[:,:,1,4])
                        return lfilter([.04],[1,-.95],gate,axis=1)[:,1000:3000]
                    stim,base=components(trial),components(blank)
                    net=stim-base
                    voltage,uniform=[a[:,1000:3000,:,0]*1000 for a in (trial,blank)]
                    spikes,spont=[a[:,1000:3000,:,3].sum((1,2)).astype(int) for a in (trial,blank)]
                    diff=net[0]-net[1]
                    row=dict(seed=seed,order="AB" if slot==1 else "BA",mode=mode,odor=odor,
                             spikes=spikes.tolist(),blank_spikes=spont.tolist(),
                             gate_mV=float(stim.mean()),blank_mV=float(base.mean()),
                             common_mV=float(net.mean()),net_diff_mV=float(diff.mean()),
                             abs_diff_mV=float(abs(diff).mean()),
                             raw_abs_diff_mV=float(abs(stim[0]-stim[1]).mean()))
                    if not spikes.any():
                        a=trial[:,:3000]
                        np.testing.assert_array_equal(a[0,:1000,:,3],a[1,:1000,:,3])
                        assert not a[:,1000:,:,1].any()
                        avg=voltage.mean(0)
                        peak=np.unravel_index(np.argmax(avg),avg.shape)
                        margin=float(-50-avg[peak])
                        delta=abs(voltage[0]-voltage[1])
                        assert margin>0
                        row.update(margin=margin,peak_abs_mV=float(delta[peak]),
                                   max_abs_mV=float(delta.max()),peak_ratio=float(delta[peak]/margin),
                                   max_ratio=float(delta.max()/margin))
                        if not spont.any():
                            assert not blank[:,1000:3000,:,1].any()
                            np.testing.assert_allclose(voltage-uniform, np.repeat(net[:,:,None],2,axis=2),atol=1e-10,rtol=0)
                            row["actual_common_mV"]=float((voltage-uniform).mean())
                    rows.append(row)
    result={}
    for mode in ("square","triangle"):
        for odor in "AB":
            block=[r for r in rows if (r["mode"],r["odor"])==(mode,odor)]
            averages={}
            for name in ("gate_mV","blank_mV","common_mV","abs_diff_mV","raw_abs_diff_mV","net_diff_mV",
                         "margin","peak_abs_mV","max_abs_mV","peak_ratio","max_ratio","actual_common_mV"):
                v=[r[name] for r in block if name in r]
                averages[name]=dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),
                                    negative=int(np.sum(np.array(v)<0)),max=float(max(v)))
            averages["seed_common_mV"]=[float(np.mean([r["common_mV"] for r in block if r["seed"]==s])) for s in range(6)]
            result[mode+odor]=averages
    return dict(rows=rows,summary=result)


if __name__=="__main__":
    result=analyze()
    (DEST/"common.json").write_text(json.dumps(result,indent=2))
    for k,v in result["summary"].items():
        print(k)
        for key,a in v.items():
            print(key,[round(x,4) for x in (a.values() if isinstance(a,dict) else a)])
