"""Compare incremental Debug JNI state to the archived uniform-field square experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_android_square_capture import ARCHIVE, ODORS, RECORDS, expected
from check_android_square_host import PKG, DEBUG, ROOT, jdk_home


def compare(frames, trace, odor):
    if frames.shape!=(11000,71) or not np.isfinite(frames).all() or trace.shape!=(11000,46):
        raise ValueError("invalid square frame series")
    tick = np.arange(1,11001)
    np.testing.assert_array_equal(frames[:,1],tick)
    np.testing.assert_array_equal(frames[:,2],tick*.001)
    np.testing.assert_array_equal(frames[:,17:19],.5)
    np.testing.assert_array_equal(frames[:,20],ODORS.index(odor))
    np.testing.assert_array_equal(frames[:,21],6*((tick>1000)&(tick<=3000)&(odor!="blank")))
    np.testing.assert_array_equal(frames[:,30:69],trace[:,:39]*1e6)
    np.testing.assert_array_equal(frames[:,10:17],np.cumsum(trace[:,39:],axis=0))
    sides=np.diff(frames[:,69:],axis=0,prepend=np.zeros((1,2)))
    if not np.isin(sides,[0,1]).all():
        raise ValueError("invalid bilateral events")
    np.testing.assert_array_equal(sides.max(axis=1),trace[:,45])
    return dict(frames=len(frames),events=frames[-1,10:17].tolist(),
                cast_sides=frames[-1,69:].tolist(),sha256=hashlib.sha256(frames.tobytes()).hexdigest())


def run(build, key, odors, out):
    jdk=jdk_home()/"bin"
    out.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/"javac","--release","17","-d",tmp,DEBUG/"SquareBundle.java",
                        DEBUG/"SquareLive.java",ROOT/"tools/android_square_host"/PKG/"SquareLiveHost.java"],check=True)
        for odor in odors:
            ref=expected(key,odor)
            path=out/f"{key}-{odor}.bin"
            with path.open("xb") as stream:
                subprocess.run([jdk/"java","-XX:ActiveProcessorCount=1",f"-Djava.library.path={build.resolve()}",
                                "-cp",tmp,"org.oraclarva.mobile.SquareLiveHost",ARCHIVE.parent,key,odor],
                               stdout=stream,check=True)
            with np.load(RECORDS/f"{key}-{ODORS.index(odor)}.npz") as z:
                metrics=compare(np.fromfile(path,dtype="<f8").reshape(-1,71),z["trace"],odor)
            result=dict(key=key,odor=odor,reference_trace=ref["trace_sha256"],**metrics)
            path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
            print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("key")
    parser.add_argument("out",type=Path)
    parser.add_argument("--odor",choices=ODORS)
    args=parser.parse_args()
    run(args.build,args.key,[args.odor] if args.odor else ODORS,args.out)
