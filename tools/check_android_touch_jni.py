"""Verify a full 40 s Android touch JNI trial on a host JVM, with no Android device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from build_android_host_bridge import jdk_home
from export_research_bundle import ROOT, verify, digest
from export_android_touch import MANIFEST_SHA256, TOUCH_SHA256
from check_native_touch import OUT, measure


def build(folder, probe="ResearchTouchProbe", *, allocation_profile=False, implicit=False):
    import mujoco
    home = Path(mujoco.__file__).parent
    lib = next(iter([*home.glob("libmujoco.*dylib"),*home.glob("libmujoco.so*")]))
    if sys.platform=="darwin":
        target = folder/"mujoco.framework/Versions/A"
        target.mkdir(parents=True)
        (target/lib.name).symlink_to(lib)
    suffix = "dylib" if sys.platform=="darwin" else "so"
    native = ["lif_core","mobile_cast","mobile_muscles","mobile_mujoco","mobile_brain","mobile_plasticity"]
    flags = []
    if implicit:
        if probe not in ("ResearchContinuousProbe", "ResearchMemoryProbe", "ResearchLatencyProbe", "ResearchHandoffProbe", "ResearchConcurrentProbe"):
            raise ValueError("implicit is restricted to continuous JVM checks")
        flags.extend(["-DORACLARVA_JNI_IMPLICIT_TEST", "-DORACLARVA_TEST_TWO_SITE",
                      "-DORACLARVA_TEST_IMPLICIT"])
    if allocation_profile:
        native.append("mobile_alloc_profile")
        flags.append("-DORACLARVA_ALLOCATION_TEST")
    jdk = jdk_home()
    subprocess.run(["c++","-std=c++17","-ffp-contract=off","-O3","-shared","-fPIC",
                    "-Wall","-Wextra","-Werror","-DORACLARVA_MUJOCO_PROBE",*flags,
                    "-I",home/"include","-I",jdk/"include","-I",jdk/"include"/sys.platform,
                    "-I","native",*(f"native/{s}.cpp" for s in native),
                    "android/app/src/main/cpp/research_bridge.cpp",lib,
                    f"-Wl,-rpath,{folder}",f"-Wl,-rpath,{home}",
                    "-o",folder/f"liboraclarva_android.{suffix}"],cwd=ROOT,check=True)
    java = ROOT/"tools/android_host_bridge/org/oraclarva/mobile"
    subprocess.run([jdk/"bin/javac","-d",folder,java/"NativeBridge.java",java/f"{probe}.java"],check=True)
    return [jdk/"bin/java",f"-Djava.library.path={folder}","-cp",folder,"org.oraclarva.mobile."+probe]


def run(bundle,config,directory):
    if (verify(bundle)["seed"]!=0 or digest(bundle/"manifest.json")!=MANIFEST_SHA256
            or config.is_symlink() or digest(config)!=TOUCH_SHA256):
        raise ValueError("wrong seed or mismatched Android head-touch inputs")
    with tempfile.TemporaryDirectory() as tmp:
        command = build(Path(tmp))
        raw = subprocess.check_output([*command,bundle,config])
    state = np.frombuffer(raw,dtype=">f8").astype(float).reshape(40000,69)
    np.savez_compressed(directory/"touch_jni.npz",state=state)
    return state


def reference():
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    [i] = [i for i,(name,job) in enumerate(jobs) if name=="touch" and job[:2]==[0,"head_touch"]]
    original = json.loads((OUT/f"{i}.json").read_text())
    if (original["seed"],original["condition"])!=(0,"head_touch"):
        raise ValueError("wrong touch reference")
    return original


def summarize(state, original):
    if state.shape!=(40000,69) or not np.isfinite(state).all():
        raise ValueError("incomplete or nonfinite JNI frames")
    ms = np.arange(40000)
    brain = (12000<=ms)&(ms<12500)
    cord = (12000<=ms)&(ms<12002)
    for field, target in ((1,ms+1),(2,(ms+1)*.001),(20,brain*34),(21,brain*150.),(22,cord*4e-9)):
        if not np.array_equal(state[:,field],target):
            raise ValueError(f"unexpected timing or input in JNI column {field}")
    if not np.array_equal(state[:,19],np.r_[0,state[:-1,23]]):
        raise ValueError("MDN delivery is not delayed by exactly 1 ms")
    events = np.diff(state[:,[10,11,12,13,14,15,16,19,23,24]],axis=0,prepend=0)
    if np.any(events<0) or not np.array_equal(events,np.rint(events)):
        raise ValueError("invalid cumulative counts")
    trace = np.column_stack((state[:,30:69]*1e-6,events[:,:7]))
    result = measure(trace)
    poses = np.round(state[[6999,11999],30:69].reshape(2,13,3)[:,:,:2],9)
    forward = poses[1,0]-poses[1,6]
    forward /= np.linalg.norm(forward)
    pre = float((poses[1].mean(axis=0)-poses[0].mean(axis=0))@forward)
    observed = dict(pre_touch_forward_um_5s=round(pre,1), displacement_0_5s_um=round(result["backup_um"],1),
                    displacement_5_15s_um=round(result["resume_um"],1),brain_mdn_spikes=int(state[-1,23]),
                    axial_mdn_spikes=int(state[-1,24]),backup=result["backup_um"] < -20,
                    forward_resumes=result["backup_um"] < -20 and result["resume_um"] > 20)
    expected = {k:original[k] for k in observed}
    observed["A27h_A1"] = int(state[-1,10])
    expected["A27h_A1"] = original["axial_counts"].get("premotor:A27h:A1",0)
    return dict(platform="host JVM + Android research JNI",seed=0,steps=len(state),
                input=dict(brain_ms=[12000,12500],brain_neurons=34,hz=150,cord_ms=[12000,12002],
                           current_a=4e-9,interval="start inclusive, stop exclusive"),
                mdn_delivery_delay_ms=1,mdn_delivered=int(state[-1,19]),
                axial_mdn_ms=np.flatnonzero(events[:,9]).tolist(),observed=observed,expected=expected,
                matches_saved_precision=observed==expected,**result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--read-saved",action="store_true")
    parser.add_argument("--bundle",type=Path,default=ROOT/"data/local/research98/seed0")
    parser.add_argument("--config",type=Path,default=ROOT/"data/local/touch98/seed0/touch.cfg")
    args = parser.parse_args()
    if (ROOT/"data/local").resolve() not in args.output.resolve().parents:
        parser.error("choose a directory under data/local")
    if args.read_saved:
        with np.load(args.output/"touch_jni.npz",allow_pickle=False) as z:
            state = z["state"]
    else:
        args.output.mkdir(parents=True)
        state = run(args.bundle,args.config,args.output)
    result = summarize(state,reference())
    result["trace_sha256"] = digest(args.output/"touch_jni.npz")
    report = json.dumps(result,indent=2,allow_nan=False)
    (args.output/"touch_jni.json").write_text(report+"\n")
    print(report)
    if not result["matches_saved_precision"]:
        raise SystemExit(1)
