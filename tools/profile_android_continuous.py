"""Host-only JNI continuous 38 s memory and call profile, not an Android device test."""
import argparse
import json
import platform
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from check_android_touch_jni import build
from check_native_continuous import DEST, decode, compare
from export_android_conditioning import verify_training
from export_research_bundle import digest


def run(bundle, sign, *, implicit=False):
    spec = verify_training(bundle)
    if spec["training"] not in ("paired","learning_off"):
        raise ValueError("continuous trial requires paired or learning_off")
    if implicit and (
        spec["files"]["body.xml"] != "57dc9e3b5c77956a5aaa8801a37fb50bdef4f6d4e8a1196ae5a45f17ebd483f1"
        or spec["files"]["body.params"] != "14dd14587bb30bf3c08318f12f482fdcd3ad35c518df16250550a5089c7ff0bb"
    ):
        raise ValueError("Implicit derivative probe requires the original Step 98 physics")
    learn = spec["training"]=="paired"
    group = spec["group"]
    ref = json.loads((DEST/"0"/f"{int(learn)}_{group}_{sign}.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        cmd = build(Path(tmp),"ResearchMemoryProbe",allocation_profile=True,implicit=implicit)
        proc = subprocess.run([*cmd,bundle,str(sign)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-1500:])
    report = json.loads(proc.stderr)
    report["implicit"] = implicit
    report["host"] = dict(platform=platform.platform(), machine=platform.machine(),
                          manifest_sha256=digest(bundle/"manifest.json"), batch_ms=1)
    report["parity"] = compare(decode(proc.stdout,3066,(222,48),0,group,learn,sign),ref)
    return report


def summarize(report):
    samples=np.asarray(report["samples"],dtype=np.int64)
    java=np.asarray(report["java"],dtype=np.int64)
    latency=np.asarray(report["latency_ns"],dtype=np.int64)
    if (samples.shape!=(40,20) or java.shape!=(39,) or latency.shape!=(38000,)
            or not np.all(latency>0) or np.any(np.diff(samples[:,0])<0)):
        raise ValueError("wrong sample count or counters")
    diff=samples[-1]-samples[1]
    seconds=float(latency.sum()*1e-9)
    if diff[0]<=0 or diff[1]<=0 or samples[-1,4]<=0:
        raise ValueError("missing native allocation or RSS counter")
    stages=["brain","cast","axial","muscles_hold","body"]
    breakdown={stage:dict(calls=int(diff[5+i]),bytes=int(diff[10+i]),
                           seconds=float(diff[15+i]*1e-9)) for i,stage in enumerate(stages)}
    per_second=np.diff(samples[1:],axis=0)
    return dict(jni_seconds=seconds, p50_ms=float(np.percentile(latency,50)*1e-6),
                p95_ms=float(np.percentile(latency,95)*1e-6),
                rss_before=int(samples[0,3]),rss_loaded=int(samples[1,3]),rss_end=int(samples[-1,3]),
                peak_rss=int(samples[-1,4]),cpp_calls=int(diff[0]),cpp_bytes=int(diff[1]),
                cpp_calls_per_sim_s=float(diff[0]/38),cpp_bytes_per_sim_s=float(diff[1]/38),
                cpp_calls_per_jni_s=float(diff[0]/seconds),cpp_bytes_per_jni_s=float(diff[1]/seconds),
                java_driver_bytes_per_sim_s=float((java[-1]-java[0])/38),
                stages=breakdown, spike_checksum=int(samples[-1,2]), frames_sha256=report["frames"],
                intervals=[dict(second=i+1,calls=int(x[0]),bytes=int(x[1]),rss=int(samples[i+2,3]),
                                java_bytes=int(java[i+1]-java[i])) for i,x in enumerate(per_second)])


def verify_match(before, after):
    if "host" in before and before["host"] != after.get("host"):
        raise ValueError("different host or bundle")
    if (not before["parity"]["exact"] or not after["parity"]["exact"]
            or before["parity"]["native"]!=after["parity"]["native"]
            or before["frames"]!=after["frames"]
            or [s[2] for s in before["samples"]]!=[s[2] for s in after["samples"]]):
        raise ValueError("snapshot, neural event or frame mismatch")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--sign",type=int,choices=(-1,1),required=True)
    parser.add_argument("--compare",type=Path,help="previous raw report from the same case")
    parser.add_argument("--implicit",action="store_true",help="Host-only two-site and implicitfast diagnostic")
    a=parser.parse_args()
    out=run(a.bundle,a.sign,implicit=a.implicit)
    if not out["parity"]["exact"]:
        raise ValueError("Python reference mismatch")
    out["summary"]=summarize(out)
    if a.compare:
        verify_match(json.loads(a.compare.read_text()),out)
    print(json.dumps(out))
    if not out["parity"]["exact"]:
        raise SystemExit(1)
