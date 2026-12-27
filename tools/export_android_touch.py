"""Write only the verified seed-0 head-touch input list. Never advance the model."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from export_research_bundle import ROOT, digest, verify
from check_native_touch import OUT, baseline, protocol_fields
from run_brain_odor_navigation import BrainContext, make_larva


MANIFEST_SHA256 = "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f"
TOUCH_SHA256 = "429fae965583c14d752fee62c93cc360eb72d1922a63e0bdff68d4d04d5d5cb7"


def export_touch(base, path):
    if (ROOT/"data/local").resolve() not in path.resolve().parents or path.name!="touch.cfg":
        raise ValueError("use data/local/.../touch.cfg")
    if verify(base)["seed"]!=0 or digest(base/"manifest.json")!=MANIFEST_SHA256:
        raise ValueError("expected the uniform seed 0 bundle")
    ref = baseline()
    p = ref["parameters"]
    ctx = BrainContext.load(ref["fit"],p["bg_hz"],p["bg_mv"],{"PDM-DN":p["pdm_input_gain"]})
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    [job] = [j for kind,j in jobs if kind=="touch" and j[:2]==[0,"head_touch"]]
    fields = protocol_fields(job,make_larva(dict(p,seed=0))[0].protocol,ctx)
    if fields[:6]!=[12000,12500,150.,12002,4e-9,1] or len(fields)!=40 or len(set(fields[6:]))!=34:
        raise ValueError("unexpected head-touch inputs")
    payload = (" ".join(map(str,fields))+"\n").encode("ascii")
    if hashlib.sha256(payload).hexdigest()!=TOUCH_SHA256:
        raise ValueError("changed sensory input order or population")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(payload)
    return dict(seed=0, protocol="head_touch", manifest=digest(base/"manifest.json"), touch=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--base",type=Path,default=ROOT/"data/local/research98/seed0")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED")!="0":
        parser.error("set PYTHONHASHSEED=0")
    print(json.dumps(export_touch(args.base,args.output),indent=2))
