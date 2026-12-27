"""Host-only matched-central-slope field control. Never edit the shared loop."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from observe_bilateral import DEST as SOURCE, base, prepare
from audit_first_heading import classify

DEST = SOURCE.parent/"tanh_extent98"


def build(root):
    native = base.ROOT/"native"
    text = (native/"research_loop.hpp").read_text()
    line = "return std::clamp(baseline + gx*x[0] + gy*x[1], 0., 1.);"
    if text.count(line)!=1:
        raise ValueError("Unexpected field implementation")
    modified = text.replace(line, "if (smooth) return baseline + .5*std::tanh(2.*gy*x[1]);\n      "+line)
    (root/"research_loop.hpp").write_text(modified.replace('#include "',f'#include "{native}/'))
    (root/"probe.cpp").write_text('''#include <cmath>
#include <iostream>
static bool smooth = false;
#include "research_loop.hpp"
int main(int argc, char** argv) {
  if (argc!=4) return 2;
  smooth = std::stoi(argv[3])==1;
  const double g = std::stod(argv[2]);
  oraclarva::ResearchLoop loop(argv[1]);
  for (int t=0; t<20000; ++t) {
    const double ys[] = {loop.body().HeadSurfaceMeters(true)[1], loop.body().HeadSurfaceMeters(false)[1]};
    const auto row = loop.Step(.5,0.,g);
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(double)*row.size());
    std::cout.write(reinterpret_cast<const char*>(ys),sizeof(ys));
  }
  return std::cout.good()?0:1;
}
''')
    return base.build(root,driver=os.path.relpath(root/"probe",native),counter=True,thin=True)


def run(root,exe,seed,sign):
    def simulate(smooth):
        raw = subprocess.check_output([exe,root/f"seed{seed}",str(5000*sign),str(int(smooth))])
        a = np.frombuffer(raw,np.float64).reshape(20000,48)
        if not np.isfinite(a).all():
            raise ValueError("Invalid output")
        return a
    with np.load(SOURCE/f"{seed}_{sign}.npz") as z:
        original=z["trace"][:20000,:46]
    if seed==0:
        np.testing.assert_array_equal(simulate(False)[:,:46],original)
    a=simulate(True)
    trace=a[:,:46]
    c=.5+.5*np.tanh(10000*sign*a[:,46:])
    np.savez_compressed(DEST/f"{seed}_{sign}.npz",trace=trace,sensor_y_m=a[:,46:],concentration=c)
    old=classify(original,sign)
    new=classify(trace,sign)
    row=dict(seed=seed,sign=sign,original=old,tanh=new,delta=sign*(new["y_um"]-old["y_um"]),
             low_ms=int((c==0).all(1).sum()),high_ms=int((c==1).all(1).sum()))
    print(seed,sign,row["delta"],flush=True)
    return row


def main():
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=build(root)
        prepare(root)
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(run,root,exe,i,s) for i in range(6) for s in (-1,1)]
            rows=[j.result() for j in jobs]
    delta=np.array([r["delta"] for r in rows]).reshape(6,2).mean(1)
    result=dict(rows=rows,delta=delta.tolist(),mean=float(delta.mean()),
                passed=bool((delta>0).sum()>=5 and delta.mean()>0))
    (DEST/"report.json").write_text(json.dumps(result,indent=2))
    print(result["delta"],result["mean"],result["passed"])


if __name__=="__main__":
    main()
