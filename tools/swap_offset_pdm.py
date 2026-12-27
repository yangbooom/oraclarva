"""Paired PDM-only swaps in the isolated cast circuit, with recipient steering fixed."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from cut_offset_gate import SOURCE, ROOT, stats

DEST=SOURCE.parent/"offset_pdm_swap98"


def build(root):
    native=ROOT/"native"
    (root/"driver.cpp").write_text('''#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  unsigned char input[13000][3];
  while (std::cin.read(reinterpret_cast<char*>(input),sizeof(input))) {
    oraclarva::MobileCast detector(argv[1]);
    for (const auto& x : input) {
      const auto a=detector.Begin({x[0],x[1],x[2]});
      const unsigned char row[]={a.cast[0],a.cast[1],!a.a1_currents.empty()};
      std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      detector.End({});
    }
  }
  return std::cin.gcount()==0 && std::cout.good()?0:1;
}
''')
    exe=root/"driver"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-I",native,native/"lif_core.cpp",
                    native/"mobile_cast.cpp",root/"driver.cpp","-o",exe],check=True)
    return exe


def run(exe,seed):
    config=ROOT/f"data/local/research98/seed{seed}/cast"
    if float(config.read_text().split()[15])!=0:
        raise ValueError("Unexpected direct steering current")
    raw=np.zeros((2,2,2,13000,3),np.int64)
    ref=np.zeros_like(raw)
    for order in (1,2):
        for arm,(slot,g) in enumerate(((3-order,"B+"),(order,"A+"))):
            with np.load(SOURCE/f"{seed}-{slot}-{g}.npz") as trained, np.load(
                SOURCE.parent/f"naive_ms98/{seed}-{slot}-{g}-A-0.npz") as blank:
                for mode,z in enumerate((trained,blank)):
                    cols=[z["names"].tolist().index(k) for k in ("left","right","PDM-DN")]
                    raw[order-1,mode,arm]=z["counts"][:13000,cols]
                    ref[order-1,mode,arm]=trained["events" if mode==0 else "blank_cast"][:,:3]
    intact=np.zeros_like(raw,dtype=np.uint8)
    intact[...,1:,:]=raw[...,:-1,:]
    np.testing.assert_array_equal(intact[...,1:,:],raw[...,:-1,:])
    swapped=intact.copy()
    swapped[...,2]=intact[:,:,::-1,:,2]
    np.testing.assert_array_equal(swapped[...,:2],intact[...,:2])
    inputs=np.stack([intact,swapped])
    buf=subprocess.check_output([exe,config],input=inputs.tobytes())
    out=np.frombuffer(buf,np.uint8).reshape(inputs.shape)
    np.testing.assert_array_equal(out[0],ref)
    np.savez_compressed(DEST/f"{seed}.npz",inputs=inputs,events=out)


def audit():
    events=[]
    inputs=[]
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z:
            events.append(z["events"])
            inputs.append(z["inputs"])
    # seed, intervention, order, field, training recipient, time, channel
    x=np.stack(events)
    u=np.stack(inputs)
    np.testing.assert_array_equal(u[:,1,...,2],u[:,0,:,:,::-1,:,2])
    np.testing.assert_array_equal(u[:,1,...,:2],u[:,0,...,:2])
    result={}
    for lo,hi in ((0,13000),(1000,3000),(3000,13000)):
        block=x[...,lo:hi,:]
        out={}
        for m,mode in enumerate(("triangle","blank")):
            for name,cols in (("cast",slice(0,2)),("a1",slice(2,3))):
                normal=block[:,0,:,m,:,:,cols]
                swapped=block[:,1,:,m,:,:,cols]
                differs=np.any(normal[:,:,0]!=normal[:,:,1],axis=(2,3))
                donor=np.all(swapped==normal[:,:,::-1],axis=(2,3,4))
                recipient=np.all(swapped==normal,axis=(2,3,4))
                out[mode+"_"+name]=dict(different=int(differs.sum()),
                    donor_when_different=int((donor&differs).sum()),
                    recipient_when_different=int((recipient&differs).sum()),
                    ties_preserved=int((~differs&donor).sum()),
                    mismatch_cells=int(np.sum(swapped!=normal[:,:,::-1])))
        c=block[...,:2].sum((-1,-2),dtype=np.int64)
        net=c[:,:,:,0]-c[:,:,:,1]
        contrast=(net[:,:,:,0]-net[:,:,:,1]).mean(2)
        out["normal"]=stats(contrast[:,0])
        out["swapped"]=stats(contrast[:,1])
        out["reversed"]=bool(np.array_equal(contrast[:,0],-contrast[:,1]))
        result[f"{lo}-{hi}"]=out
    old=json.loads((SOURCE/"report.json").read_text())["3000-13000"]
    np.testing.assert_array_equal(result["3000-13000"]["normal"]["delta"],old["net"]["counts"]["delta"])
    return result


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for seed in range(6):
            run(exe,seed)
    results=audit()
    (DEST/"report.json").write_text(json.dumps(results,indent=2))
    print(results)
