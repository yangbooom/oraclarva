"""Opt-in host comparison for redundant actuator control clamping, one serial worker."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from check_native_research import build, compare_trace
from export_research_bundle import ROOT, verify


def check_bounds(bounds,limited):
    if (bounds.shape!=(499,2) or not np.all(bounds==[0.,1.])
            or limited.shape!=(499,) or not np.all(limited==1)):
        raise ValueError("all 499 verified actuator inputs must be limited to [0,1]")


def candidate_xml(src):
    alternate,n=re.subn(r'(<option [^<>]*?)/>',r'\1><flag clampctrl="disable"/></option>',src)
    if n!=1 or "clampctrl" in src:
        raise ValueError("expected the original Step 98 option element")
    return alternate


def summarize(pairs):
    times=np.asarray(pairs,dtype=float)
    if (times.ndim!=2 or times.shape[1]!=2 or not len(times) or len(times)%2
            or np.any(times<=0) or not np.isfinite(times).all()):
        raise ValueError("need balanced matched runtimes")
    a,b=times.sum(axis=0)
    return dict(baseline_s=float(a), candidate_s=float(b), change_pct=float((b/a-1)*100),
                paired_wins=int(np.sum(times[:,1]<times[:,0])),blocks=len(times),
                median_delta_ms=float(np.median(times[:,1]-times[:,0])*1000))


def verify_model(source,alternate):
    import mujoco as mj
    base,candidate=(mj.MjModel.from_xml_string(s) for s in (source,alternate))
    check_bounds(base.actuator_ctrlrange,base.actuator_ctrllimited)
    if base.nplugin or base.opt.disableflags or candidate.opt.disableflags!=int(mj.mjtDisableBit.mjDSBL_CLAMPCTRL):
        raise ValueError("unexpected plugin or disable flags")
    # The two compiled models must serialize identically after masking this one test bit.
    candidate.opt.disableflags=base.opt.disableflags
    def serialize(model):
        data=np.zeros(mj.mj_sizeModel(model),dtype=np.uint8)
        mj.mj_saveModel(model,None,data)
        return data.tobytes()
    if serialize(base)!=serialize(candidate):
        raise ValueError("unexpected compiled model difference")


def run(folder,blocks):
    spec=verify(folder)
    source=(folder/"body.xml").read_text()
    alternate=candidate_xml(source)
    verify_model(source,alternate)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        copy=root/"candidate"
        copy.mkdir()
        for name in spec["files"]:
            if name!="body.xml":
                shutil.copyfile(folder/name,copy/name)
        (copy/"body.xml").write_text(alternate)
        exe=build(root,driver="research_control_clamp")
        proc=subprocess.run([exe,folder,copy,str(blocks)],capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-500:])
        timings=json.loads(proc.stderr)
    trace=np.frombuffer(proc.stdout,dtype=np.float64).reshape(blocks*250,46)
    base=ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
    with np.load(base/f"seed{spec['seed']}.npz") as ref:
        parity=compare_trace(trace,ref)
    if len(timings)!=blocks or not parity["exact"] or verify(folder)!=spec:
        raise ValueError("trial count, original bundle or reference mismatch")
    return dict(seed=spec["seed"],body_sha256=spec["files"]["body.xml"],parity=parity,
                trace_sha256=hashlib.sha256(proc.stdout).hexdigest(),block_ms=250,
                **summarize(timings),pairs_s=timings)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--blocks",type=int,default=40)
    args=parser.parse_args()
    if not 2<=args.blocks<=400 or args.blocks%2:
        parser.error("choose an even number of blocks from 2 through 400")
    print(json.dumps(run(args.bundle,args.blocks),indent=2))
