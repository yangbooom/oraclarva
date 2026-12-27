"""Isolated 13 s cast replay. Remove only the PDM gate current in a temporary fixture."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from audit_long_offset import DEST as SOURCE, stats
from audit_cast_voltage import ROOT

DEST=SOURCE.parent/"offset_gate_cut98"


def build(root):
    native=ROOT/"native"
    (root/"driver.cpp").write_text('''#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if (argc!=3) return 2;
  unsigned char input[13000][3];
  while (std::cin.read(reinterpret_cast<char*>(input),sizeof(input))) {
    oraclarva::MobileCast intact(argv[1]), cut(argv[2]);
    for (const auto& x : input) {
      const auto a=intact.Begin({x[0],x[1],x[2]});
      const auto b=cut.Begin({x[0],x[1],x[2]});
      if (intact.gate()!=cut.gate()) return 3;
      for (const auto* f : {&a,&b}) {
        const unsigned char row[]={f->cast[0],f->cast[1],!f->a1_currents.empty()};
        std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      }
      intact.End({});
      cut.End({});
    }
  }
  return std::cin.gcount()==0 && std::cout.good()?0:1;
}
''')
    exe=root/"driver"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-I",native,native/"lif_core.cpp",
                    native/"mobile_cast.cpp",root/"driver.cpp","-o",exe],check=True)
    return exe


def run(root,exe,seed):
    folder=ROOT/f"data/local/research98/seed{seed}"
    text=(folder/"cast").read_text()
    words=text.split()
    if words[0]!="OLCAST01" or float(words[12])!=8e-12:
        raise ValueError("Unexpected gate coefficient")
    words[12]="0"
    (root/"cast").write_text(" ".join(words)+"\n")
    for name in ("cast.steer","cast.hold"):
        shutil.copyfile(folder/name,root/name)
    keys,inputs,expected=[],[],[]
    for slot in (1,2):
        for group in ("A+","B+"):
            with np.load(SOURCE/f"{seed}-{slot}-{group}.npz") as trained, np.load(
                SOURCE.parent/f"naive_ms98/{seed}-{slot}-{group}-A-0.npz") as blank:
                for mode,z in (("triangle",trained),("blank",blank)):
                    cols=[z["names"].tolist().index(k) for k in ("left","right","PDM-DN")]
                    keys.append((str(slot),group,mode))
                    inputs.append(z["counts"][:13000,cols])
                    expected.append(trained["events" if mode=="triangle" else "blank_cast"][:,:3])
    raw=np.stack(inputs)
    delayed=np.zeros_like(raw,dtype=np.uint8)
    delayed[:,1:]=raw[:,:-1]
    np.testing.assert_array_equal(delayed[:,1:],raw[:,:-1])
    buf=subprocess.check_output([exe,folder/"cast",root/"cast"],input=delayed.tobytes())
    events=np.frombuffer(buf,np.uint8).reshape(8,13000,2,3)
    np.testing.assert_array_equal(events[:,:,0],np.stack(expected))
    np.savez_compressed(DEST/f"{seed}.npz",keys=keys,events=events)


def audit():
    rows=[]
    for i in range(6):
        with np.load(DEST/f"{i}.npz") as z:
            d=dict(zip(map(tuple,z["keys"].tolist()),z["events"],strict=True))
        rows.append([[ [d[str(slot),group,mode] for mode in ("triangle","blank")]
                         for slot,group in ((3-s,"B+"),(s,"A+"))] for s in (1,2)])
    x=np.array(rows)
    summary={}
    for lo,hi in ((0,1000),(1000,3000),(3000,13000)):
        c=x[:,:,:,:,lo:hi,:,:2].sum((4,6),dtype=np.int64)
        net=c[:,:,:,0]-c[:,:,:,1]
        contrast=(net[:,:,0]-net[:,:,1]).mean(1)
        delta=(c[...,0]-c[...,1]).mean((1,2))
        summary[f"{lo}-{hi}"]=dict(totals=c.sum((0,1,2)).tolist(),
            by_group=c.sum((0,1)).tolist(),triangle=stats(delta[:,0]),blank=stats(delta[:,1]),
            intact=stats(contrast[:,0]),cut=stats(contrast[:,1]),
            interaction=stats(contrast[:,0]-contrast[:,1]))
    old=json.loads((SOURCE/"report.json").read_text())["3000-13000"]
    np.testing.assert_array_equal(summary["3000-13000"]["intact"]["delta"],old["net"]["counts"]["delta"])
    return summary


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root)
        for seed in range(6):
            run(root,exe,seed)
    results=audit()
    (DEST/"report.json").write_text(json.dumps(results,indent=2))
    for k,v in results.items():
        print(k,v)
