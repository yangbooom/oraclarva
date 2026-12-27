"""Observe individual steering spikes without changing the saved swap stimulus."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from audit_swap_relay import ROOT, SOURCE

DEST=SOURCE.parent/"swap_relay98"


def build(root):
    native=ROOT/"native"
    text=(native/"mobile_cast.cpp").read_text()
    marker="  const auto spikes = steering_.Step(external);"
    if text.count(marker)!=1:
        raise ValueError("Unexpected steering code")
    hook="""
  std::fill(observed,observed+10,0);
  for (auto id:spikes) observed[id]=1;
"""
    (root/"observer.cpp").write_text("extern unsigned char observed[10];\n"+text.replace(marker,marker+hook))
    (root/"driver.cpp").write_text('''#include "mobile_cast.hpp"
#include <iostream>
unsigned char observed[10]{};
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  unsigned char input[13000][3];
  while (std::cin.read(reinterpret_cast<char*>(input),sizeof(input))) {
    oraclarva::MobileCast detector(argv[1]);
    for (const auto& x : input) {
      auto f=detector.Begin({x[0],x[1],x[2]});
      const unsigned char row[]={f.cast[0],f.cast[1],!f.a1_currents.empty()};
      std::cout.write(reinterpret_cast<const char*>(observed),sizeof(observed));
      std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      detector.End({});
    }
  }
  return std::cin.gcount()==0 && std::cout.good()?0:1;
}
''')
    exe=root/"record"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-I",native,
                    native/"lif_core.cpp",root/"observer.cpp",root/"driver.cpp","-o",exe],check=True)
    return exe


def record(exe,seed):
    with np.load(SOURCE/f"{seed}.npz") as z:
        x=z["inputs"]
        expected=z["events"]
    assert x.dtype==np.uint8 and x.shape==(2,2,2,2,13000,3)
    config=ROOT/f"data/local/research98/seed{seed}/cast"
    buf=subprocess.check_output([exe,config],input=x.tobytes())
    a=np.frombuffer(buf,np.uint8).reshape(*x.shape[:-1],13)
    np.testing.assert_array_equal(a[...,10:],expected)
    np.testing.assert_array_equal(a[...,8:10],expected[...,:2])
    np.savez_compressed(DEST/f"{seed}.npz",spikes=a[...,:10])


def reconstruct(spikes):
    relay=spikes[...,:2]
    premotor=spikes[...,2:4]
    seen=np.zeros_like(relay)
    seen[...,1:,:]=np.logical_or.accumulate(relay[...,:-1,:],axis=-2)
    direct=np.zeros_like(relay)
    direct[...,1:,:]=(premotor & seen & ~relay)[...,:-1,:]
    return relay,premotor,seen,direct


def audit():
    prior=json.loads((SOURCE/"relay.json").read_text())
    reference={(r["seed"],r["order"],r["mode"],r["receiver"]):r["mismatches"] for r in prior["rows"]}
    details=[]
    directions=[]
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z:
            spikes=z["spikes"].astype(bool)
        relay,premotor,seen,direct=reconstruct(spikes)
        with np.load(SOURCE/f"{seed}.npz") as z:
            np.testing.assert_array_equal(direct.any(-1),z["events"][...,2])
        for i,order in enumerate(("AB","BA")):
            for j,mode in enumerate(("triangle","blank")):
                for k,group in enumerate(("B+","A+")):
                    a,b=(1,i,j,k),(0,i,j,1-k)
                    diff=np.flatnonzero(direct[a].any(1)!=direct[b].any(1))
                    assert diff.tolist()==reference[seed,order,mode,group]
                    ident=dict(seed=seed,order=order,mode=mode,receiver=group)
                    directions.append(dict(**ident,relay=int((relay[a]!=relay[b]).any(1).sum()),
                                           premotor=int((premotor[a]!=premotor[b]).any(1).sum()),
                                           direct=int((direct[a]!=direct[b]).any(1).sum()),aggregate=len(diff)))
                    for t in diff:
                        on,off=(a,b) if direct[a][t].any() else (b,a)
                        for side in np.flatnonzero(direct[on][t]):
                            n=t-1
                            if not premotor[off][n,side]:
                                reason="absent_premotor"
                            elif not seen[off][n,side]:
                                reason="no_history"
                            elif relay[off][n,side]:
                                reason="simultaneous_relay"
                            else:
                                raise ValueError("Unexplained direct input")
                            different=np.flatnonzero(relay[on][:n+1,side]!=relay[off][:n+1,side])
                            if not different.size:
                                raise ValueError("Missing upstream difference")
                            details.append(dict(**ident,tick=int(t),side=int(side),reason=reason,
                                                on="swap" if on==a else "donor",
                                                last_relay_delta=int(n-different[-1]),
                                                other_relay=bool(relay[off][n,side])))
    summary={}
    for mode in ("triangle","blank"):
        d=[r for r in directions if r["mode"]==mode]
        e=[r for r in details if r["mode"]==mode]
        summary[mode]=dict(reasons=dict(Counter(r["reason"] for r in e)),
            directions={k:sum(r[k]>0 for r in d) for k in ("relay","premotor","direct","aggregate")},
            ticks={k:sum(r[k] for r in d) for k in ("relay","premotor","direct","aggregate")},
            concurrent_without_premotor=sum(r["other_relay"] and r["reason"]=="absent_premotor" for r in e))
    return dict(summary=summary,directions=directions,details=details)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for seed in range(6):
            record(exe,seed)
    data=audit()
    (DEST/"report.json").write_text(json.dumps(data,indent=2))
    print(data["summary"])
