"""60 Hz host timing, checked against a saved 1 ms live JNI trace and the original 46 columns."""
import hashlib
import json
import sys
import subprocess

import numpy as np

from check_android_square_capture import ARCHIVE, RECORDS, ODORS, expected
from check_android_square_live import compare

ROW = np.dtype([("slot","<i8"),("start","<i8"),("elapsed","<i8"),("frame","<f8",71)])


def analyze(rows, base):
    if len(rows)<2 or base.shape!=(11000,71):
        raise ValueError("incomplete square display")
    slots, start, elapsed, frames = (rows[name] for name in ROW.names)
    ticks=frames[:,1]
    batches=np.diff(ticks)
    if (slots[0]!=0 or np.any(np.diff(slots)<=0) or np.any(elapsed<=0)
            or np.any(start<slots*10**9//60) or np.any(start[1:]<start[:-1]+elapsed[:-1])):
        raise ValueError("bad display timing")
    if (ticks[0]!=0 or ticks[-1]!=11000 or not np.isfinite(frames).all() or np.any(ticks%1)
            or np.any(batches<0) or np.any(batches>50) or not np.any(batches>1)):
        raise ValueError("bad display clock or no multi-tick batch")
    initial = frames[ticks==0]
    if (np.any(initial[:,2]!=0) or np.any(initial[:,10:17]!=0) or np.any(initial[:,69:]!=0)
            or np.any(initial[:,17:19]!=.5) or np.any(initial[:,20]!=base[0,20]) or np.any(initial[:,21]!=0)):
        raise ValueError("bad initial state")
    advanced = ticks>0
    target=base[ticks[advanced].astype(int)-1]
    if not np.array_equal(frames[advanced],target):
        idx,col=np.argwhere(frames[advanced]!=target)[0]
        raise ValueError(f"different display state at tick {int(target[idx,1])}, column {col}")
    # Distinguish gaps before the next selected deadline from late starts.
    # Neither component implies the thread was idle or blocked on GPU work.
    previous=np.r_[np.int64(0),start[:-1]+elapsed[:-1]]
    deadline=slots*10**9//60
    before=np.maximum(0,deadline-previous)
    late=start-np.maximum(deadline,previous)
    wall_ns=dict(display=int(elapsed.sum()),between_slots=int(before.sum()),late_start=int(late.sum()))
    if sum(wall_ns.values())!=start[-1]+elapsed[-1]:
        raise ValueError("inconsistent slot accounting")
    wall=sum(wall_ns.values())/1e9
    lag=(start+elapsed)/1e6-ticks
    return dict(wall_ns=wall_ns,ticks=int(ticks[-1]), matched=int(advanced.sum()), samples=len(rows),
                repeated=int((batches==0).sum()), missed_slots=int(slots[-1]+1-len(rows)),
                batch_p50_p95=np.percentile(batches,[50,95]).tolist(),
                display_ms_p50_p95=np.percentile(elapsed/1e6,[50,95]).tolist(),
                lag_ms_p50_p95=np.percentile(lag,[50,95]).tolist(),
                wall_seconds=float(wall), realtime=float(11/wall))


def reference(build, key, odor):
    info=expected(key,odor)
    path=build/"series"/f"{key}-{odor}.bin"
    raw=path.read_bytes()
    data=np.frombuffer(raw,dtype="<f8").reshape(-1,71)
    with np.load(RECORDS/f"{key}-{ODORS.index(odor)}.npz") as z:
        metrics=compare(data,z["trace"],odor)
    saved=json.loads(path.with_suffix(".json").read_text())
    if saved!=dict(key=key,odor=odor,reference_trace=info["trace_sha256"],**metrics):
        raise ValueError("stored one-tick report mismatch")
    return data


def breakdown(text, rows):
    lines = [line.split()[1:] for line in text.splitlines() if line.startswith("SQUARE_TIMING ")]
    if len(lines)!=1 or len(lines[0])!=6:
        raise ValueError("missing or duplicate SquareFrames profile")
    n,*durations=map(int,lines[0])
    if (n!=len(rows) or min(durations)<0 or sum(durations[:-1])>int(rows["elapsed"].sum())
            or sum(durations)>int(rows["start"][-1]+rows["elapsed"][-1])):
        raise ValueError("invalid internal timing")
    return dict(zip(("jni","verify","callback","other","gaps"),durations,strict=True))


def measure(java, cp, build, key, odor, output, async_physics=False):
    base=reference(build,key,odor)
    if output.suffix!=".bin" or output.with_suffix(".json").exists():
        raise ValueError("use a new .bin and .json path")
    cmd = [java,"-XX:ActiveProcessorCount=1",f"-Djava.library.path={build.resolve()}",
           "-cp",cp,"org.oraclarva.mobile.SquarePacingProbeKt",ARCHIVE.parent,key,odor]
    if async_physics:
        cmd.append("--async-physics")
    with output.open("xb") as stream:
        proc=subprocess.run(cmd, stdout=stream, stderr=subprocess.PIPE, text=True)
    if proc.returncode:
        print(proc.stderr,file=sys.stderr)
        proc.check_returncode()
    raw=output.read_bytes()
    rows=np.frombuffer(raw,dtype=ROW)
    report=dict(adapter_ns=breakdown(proc.stderr,rows),key=key,odor=odor,sha256=hashlib.sha256(raw).hexdigest(),
                **analyze(rows,base))
    with output.with_suffix(".json").open("x") as summary:
        json.dump(report,summary,indent=2)
    return report
