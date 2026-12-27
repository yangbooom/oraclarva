"""Observe pre-reset voltages and refractory ticks of the isolated cast detector."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/indexed_cast_time98"
DEST = SOURCE.parent/"cast_voltage98"


def build(root):
    native = ROOT/"native"
    text = (native/"lif_core.cpp").read_text()
    markers = ("      --refractory_steps_[neuron_id];","    voltage_v_[neuron_id] += dv;")
    if any(text.count(m)!=1 for m in markers):
        raise ValueError("Unexpected LIF update")
    hook = """
    if (neuron_count_==10 && neuron_id>=8) {
      sample[neuron_id-8][0]=voltage_v_[neuron_id];
      sample[neuron_id-8][1]=refractory_steps_[neuron_id];
      sample[neuron_id-8][2]=config_.v_threshold_v;
    }
"""
    text=text.replace(markers[0],hook+markers[0]).replace(markers[1],markers[1]+hook)
    (root/"lif.cpp").write_text("extern double sample[2][6];\n"+text)
    (root/"record.cpp").write_text('''#include "mobile_cast.hpp"
#include <iostream>
double sample[2][6]{};
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  unsigned char input[4000][3];
  while (std::cin.read(reinterpret_cast<char*>(input),sizeof(input))) {
    oraclarva::MobileCast detector(argv[1]);
    for (const auto& x : input) {
      auto frame=detector.Begin({x[0],x[1],x[2]});
      for (int side=0;side<2;++side) {
        sample[side][3]=frame.cast[side];
        sample[side][4]=detector.gate();
        sample[side][5]=detector.adaptation()[side];
      }
      std::cout.write(reinterpret_cast<char*>(sample),sizeof(sample));
      detector.End({});
    }
  }
  return std::cin.gcount()==0 && std::cout.good()?0:1;
}
''')
    exe=root/"record"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-I",native,root/"lif.cpp",
                    native/"mobile_cast.cpp",root/"record.cpp","-o",exe],check=True)
    return exe


def replay(exe,seed):
    with np.load(SOURCE/f"{seed}.npz") as z:
        raw,names,events,keys=[z[k] for k in ("counts","names","events","keys")]
    columns=[names.tolist().index(k) for k in ("left","right","PDM-DN")]
    x=np.zeros((20,4000,3),np.uint8)
    x[:,1:]=raw[:,:-1,columns]
    np.testing.assert_array_equal(x[:,1:],raw[:,:-1,columns])
    output=subprocess.check_output([exe,ROOT/f"data/local/research98/seed{seed}/cast"],input=x.tobytes())
    a=np.frombuffer(output,np.float64).reshape(20,4000,2,6)
    np.testing.assert_array_equal(a[:,:,:,3],events[:,:,:2])
    np.testing.assert_array_equal((a[:,:,:,1]==0)&(a[:,:,:,0]>=a[:,:,:,2]),events[:,:,:2])
    expected=np.zeros_like(a[:,:,:,1])
    expected[:,1:]=2*events[:,:-1,:2]
    expected[:,2:]+=events[:,:-2,:2]
    np.testing.assert_array_equal(a[:,:,:,1],expected)
    if not np.isfinite(a).all() or not np.all(a[:,:,:,2]==-.05):
        raise ValueError("Invalid records")
    np.savez_compressed(DEST/f"{seed}.npz",keys=keys,values=a,
                        names=["voltage_V","refractory_steps","threshold_V","spike","gate","adaptation_after"])


def audit():
    d={}
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z:
            d.update({(seed,*k):v for k,v in zip(z["keys"].tolist(),z["values"],strict=True)})
    results={}
    for mode,odor in [("blank","A"),("square","A"),("square","B"),("triangle","A"),("triangle","B")]:
        for start,end in [(1,2),(2,3),(1,3)]:
            pairs=np.array([[d[i,str(slot),"A+",mode,odor],d[i,str(3-slot),"B+",mode,odor]]
                            for i in range(6) for slot in (1,2)])[:,:,start*1000:end*1000]
            refr=pairs[...,1]>0
            gap=np.where(refr,np.inf,(pairs[...,2]-pairs[...,0])*1000).min((2,3))
            fired=pairs[...,3].any((2,3))
            diff=pairs[:,0]!=pairs[:,1]
            def differs(k):
                return diff[...,k].any((1,2))
            spike=differs(3)
            results[f"{mode}_{odor}_{start}_{end}"]=dict(
                refractory=int(refr.sum()),total=refr.size,spikes=int(pairs[...,3].sum()),
                trials_fired=int(fired.sum()),silent_gap_mV=np.percentile(gap[~fired],[0,50,100]).tolist(),
                min_gap_mV=gap.tolist(),gate_diff=int(differs(4).sum()),voltage_diff=int(differs(0).sum()),
                spike_diff=int(spike.sum()),subthreshold_only=int((differs(4)&differs(0)&~spike).sum()),
                gate_mean=float(pairs[...,4].mean()),adapt_mean=float(pairs[...,5].mean()))
    # Same local random background. Before any output mismatch, both sides
    # share refractory and adaptation histories. Only gate input differs.
    from scipy.signal import lfilter
    first_events=[]
    errors=[]
    for seed in range(6):
        folder=ROOT/f"data/local/research98/seed{seed}"
        params=(folder/"cast").read_text().split()
        gate,steering=float(params[12]),float(params[15])
        cfg={k:float(v) for line in (folder/"cast.steer").read_text().splitlines()
             if line.startswith("config ") for _,k,v in [line.split()]}
        dt=cfg["dt_s"]/cfg["tau_m_s"]
        if steering!=0:
            raise ValueError("Unexpected steering input")
        for mode in ("square","triangle"):
            for odor in "AB":
                for slot in (1,2):
                    a,b=d[seed,str(slot),"A+",mode,odor],d[seed,str(3-slot),"B+",mode,odor]
                    idx=np.flatnonzero((a[:,:,3]!=b[:,:,3]).any(1))
                    stop=int(idx[0])+1 if idx.size else len(a)
                    for side in (0,1):
                        x,y=a[:stop,side],b[:stop,side]
                        np.testing.assert_array_equal(x[:,1],y[:,1])
                        # Reset starts a fresh integration interval.
                        starts=np.flatnonzero((x[:,1]==0)&np.r_[True,x[:-1,1]>0])
                        ends=np.flatnonzero((x[:,1]==0)&np.r_[x[1:,1]>0,True])+1
                        for lo,hi in zip(starts,ends,strict=True):
                            dv=lfilter([dt*cfg["resistance_ohm"]*gate],[1.,dt-1],
                                       x[lo:hi,4]-y[lo:hi,4])
                            errors.append(float(np.max(abs(dv-(x[lo:hi,0]-y[lo:hi,0])))))
                            np.testing.assert_allclose(dv,x[lo:hi,0]-y[lo:hi,0],atol=1e-14,rtol=0)
                        if x[-1,3]!=y[-1,3]:
                            first_events.append(dict(seed=seed,slot=slot,mode=mode,odor=odor,
                                side=side,tick=stop-1,A_mV=x[-1,0]*1000,B_mV=y[-1,0]*1000))
    results["verification"]=dict(max_error_V=max(errors),first_events=first_events)
    return results


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for seed in range(6):
            replay(exe,seed)
    stats=audit()
    (DEST/"report.json").write_text(json.dumps(stats,indent=2))
    for key,r in stats.items():
        if key=="verification":
            print(r)
            continue
        print(key,*(r[k] for k in ("refractory","spikes","trials_fired","silent_gap_mV","gate_diff",
                                  "voltage_diff","spike_diff","subthreshold_only","gate_mean","adapt_mean")))
