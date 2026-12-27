"""Run one uninterrupted host trial and compare against continuous_experience.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_native_research import build
from export_research_bundle import ROOT, verify

DEST = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/continuous98"


def decode(raw, neurons, shape, seed, group, learn, sign, *, restore=False):
    offset = 0
    def take(dtype, dims):
        nonlocal offset
        x = np.frombuffer(raw,dtype=dtype,count=int(np.prod(dims)),offset=offset).reshape(dims)
        offset += x.nbytes
        if not np.isfinite(x).all():
            raise ValueError("nonfinite continuous trial")
        return x
    initial, frozen, last = (take("<f8",shape) for _ in range(3))
    counts = take("<i8",(neurons,))
    pose, end = (take("<f8",(13,3)) for _ in range(2))
    pdm,ticks = take("<i8",(2,))
    if offset!=len(raw) or ticks!=380000 or (initial if restore else frozen).tobytes()!=last.tobytes():
        raise ValueError("wrong record length, clock, or frozen probe")
    changed = int(np.count_nonzero(frozen!=initial))
    if ((not learn and changed) or np.any(frozen>initial) or np.any(frozen<0)
            or np.any(counts<0) or pdm<0):
        raise ValueError("unexpected weight or activity change")
    hashes = {k:hashlib.sha256(x.tobytes()).hexdigest()
              for k,x in (("km",frozen),("counts",counts),("pose",pose))}
    # Python's center uses ordered sum on per-particle metre coordinates.
    y0,y1 = (sum(map(float,xyz[:,1]))/13 for xyz in (pose,end))
    return dict(seed=seed,group=group,learn=learn,sign=sign,changed=changed,training=hashes,
                start_um=y0*1e6,delta_um=(y1-y0)*1e6,pdm=int(pdm))


def compare(row,reference):
    mismatches = [key for key in row if row[key]!=reference[key]]
    return dict(exact=not mismatches,mismatches=mismatches,native=row,reference=reference)


def run(folder, spec, group, learn, sign, *, restore=False, executable=None):
    from check_native_conditioning import prepare
    from check_native_preference import validate_training
    from export_android_conditioning import check_channels
    training = "paired" if learn else "learning_off"
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp)
        inputs = work/"inputs"
        metadata,*_ = prepare(inputs,spec["seed"],group,training)
        validate_training(inputs,spec,metadata,group,training)
        check_channels(inputs,spec["seed"])
        for name in spec["files"]:
            if name not in ("brain.olb","brain.orn"):
                shutil.copyfile(folder/name,inputs/name)
        exe = executable or build(work,driver="research_continuous")
        raw = subprocess.check_output([exe,inputs,str(sign), *(["--restore"] if restore else [])])
    sizes = metadata["populations"]
    return decode(raw,metadata["neurons"],(sizes["kc"],sizes["mbon"]),spec["seed"],group,learn,sign,restore=restore)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--group",required=True,choices=("A+","B+"))
    parser.add_argument("--learn",required=True,choices=("on","off"))
    parser.add_argument("--sign",required=True,type=int,choices=(-1,1))
    parser.add_argument("--capture-only",action="store_true",help="run even without a Python trial")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED")!="0":
        parser.error("set PYTHONHASHSEED=0")
    spec = verify(args.bundle)
    learn = args.learn=="on"
    path = DEST/str(spec["seed"])/f"{int(learn)}_{args.group}_{args.sign}.json"
    reference = None if args.capture_only else json.loads(path.read_text())
    row = run(args.bundle,spec,args.group,learn,args.sign)
    result = compare(row,reference) if reference is not None else dict(native=row,exact=None)
    print(json.dumps(result,indent=2,allow_nan=False))
    if result["exact"] is False:
        raise SystemExit(1)
