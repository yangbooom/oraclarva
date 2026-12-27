"""Compare per-ms live JNI poses and event counters with the saved headless runs."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import numpy as np
from check_indexed_jni_host import (PACKAGE,ROOT,DATA,jdk_home,paired_references,references,
                                    subprocess,tempfile,Path,json,hashlib)


def reference_path(group, odor, sign):
    if group not in ("off", "A+", "B+") or odor not in ("A", "B") or sign not in ("1", "-1"):
        raise ValueError("Unknown indexed reference")
    # references() requires both learning-off labels to have identical full traces.
    condition, label = ("learning_off", "A+") if group == "off" else ("paired", group)
    return DATA/"indexed_memory98/intact"/condition/"seed0"/f"{label}{odor}_{sign}.npz"


def bilateral_reference(group,odor,sign,trace):
    # Archived original (not the ablation) used the same first-slot graph on
    # its own observed odor history. Only paired B has these side-resolved data.
    if group not in ("A+","B+") or odor!="B":
        return None
    from audit_movement_exposure import concentrations
    width=float((ROOT/"data/local/research98/seed0/body.params").read_text().split()[21])/1000
    with np.load(DATA/f"hjk_replay98/0-1-{group}-{sign}.npz") as z:
        if z["names"].tolist()!=["left","right","mdn","forward","pdm","cast_left","cast_right"]:
            raise ValueError("unexpected replay channels")
        np.testing.assert_array_equal(z["concentration"],concentrations(trace,int(sign),width))
        sides=z["original"][:,5:7]
    if sides.shape!=(20000,2) or not np.isin(sides,[0,1]).all():
        raise ValueError("invalid replay events")
    np.testing.assert_array_equal(sides.max(1),trace[:,45])
    return sides


def verify_display_odor(values, trace, sign):
    # JNI reports the displayed (post-step) head, not the preceding sensory input.
    # For Rz(yaw) Ry(pitch), the unit head axis projects to cos(yaw) along X.
    if sign not in (-1, 1) or values.shape != (len(trace), 2):
        raise ValueError("invalid display odor condition")
    xy = trace[:, 3:5] - trace[:, :2]
    length = np.hypot(xy[:, 0], xy[:, 1])
    if np.any(length < 1e-12):
        raise ValueError("degenerate displayed head axis")
    lateral = 84.5e-6 * xy[:, 0] / length
    y = trace[:, 1]
    expected = np.clip(.5 + sign*5000*np.column_stack((y-lateral, y+lateral)), 0., 1.)
    # Rotation recovered from differences of positions, rather than native xmat.
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
    return np.max(np.abs(values-expected), axis=0)


def verify(x,trace,*,sides=None,sign=None):
    if x.shape not in ((20000,69),(20000,71)) or trace.shape!=(20000,46) or not np.isfinite(x).all():
        raise ValueError('invalid live sample')
    np.testing.assert_array_equal(x[:,1],np.arange(1,20001))
    np.testing.assert_array_equal(x[:,30:69],trace[:,:39]*1e6)
    np.testing.assert_array_equal(x[:,10:17],np.cumsum(trace[:,39:],axis=0))
    if not ((x[:,17:19]>=0)&(x[:,17:19]<=1)).all():
        raise ValueError('invalid odor')
    if sign is not None:
        verify_display_odor(x[:,17:19], trace, sign)
    if x.shape[1] == 71:
        increments = np.diff(x[:, 69:71], axis=0, prepend=np.zeros((1, 2)))
        if not (np.isin(increments, [0, 1]).all() and
                np.array_equal(increments.max(axis=1), trace[:, 45])):
            raise ValueError("invalid bilateral cast increments or event union")
    if sides is not None and (x.shape[1]!=71 or not np.array_equal(increments,sides)):
        raise ValueError("wrong bilateral cast direction")
    # Old baselines hash the 69 common columns. Saved traces contain only the union.
    return hashlib.sha256(x[:, :69].tobytes()).hexdigest()


def run(build, case=None, baseline=None, *, workers=4, side_refs=None, capture=None):
    if capture is not None and (not case or capture.exists()):
        raise ValueError("use a new --capture file with one --case")
    jdk=jdk_home()/'bin'
    controls = references()
    if case is not None and case.startswith("off/"):
        expected = {"off/"+key: value for key, value in controls.items()}
    else:
        _, expected = paired_references(controls)
    if side_refs is not None:
        if case is not None:
            raise ValueError("bilateral panel requires all cases")
        expected.update({"off/"+k:v for k,v in controls.items()})
        if set(expected)!=set(side_refs):
            raise ValueError("missing bilateral reference")
    if case is not None and case not in expected:
        raise ValueError("Unknown indexed trial")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/'javac','--release','17','-d',tmp,
                        ROOT/'android/app/src/debug/java'/PACKAGE/'IndexedProbe.java',
                        ROOT/'tools/android_host_bridge'/PACKAGE/'IndexedLiveHost.java'],check=True)
        def trial(key):
            group,odor,sign=key.split('/')
            raw=subprocess.check_output([jdk/'java','-Xcheck:jni','-XX:ActiveProcessorCount=1',
                f'-Djava.library.path={build}', '-cp',tmp,'org.oraclarva.mobile.IndexedLiveHost',
                ROOT/'data/local/conditioning98/android-dual/seed0',tmp,DATA/'cross_square98',group,odor,sign])
            x=np.frombuffer(raw,'<f8').reshape(20000,71)
            with np.load(reference_path(group,odor,sign)) as z:
                trace=z['trace']
            if hashlib.sha256(trace.tobytes()).hexdigest()!=expected[key].split('/')[-1]:
                raise ValueError(f"Changed headless reference for {key}")
            sides=side_refs[key] if side_refs is not None else bilateral_reference(group,odor,sign,trace)
            digest=verify(x,trace,sides=sides,sign=int(sign))
            if baseline is not None and digest != baseline[key]:
                raise ValueError(f"Live 69-column mismatch for {key}")
            if capture is not None:
                errors = verify_display_odor(x[:,17:19], trace, int(sign))
                with capture.open("xb") as stream:
                    np.savez_compressed(stream, case=key, frames=x, max_abs_odor_error=errors, digest=digest)
                print(key, "max_abs_odor_error_LR", errors.tolist(), flush=True)
            print(key,digest,flush=True)
            return key,digest
        if case is not None:
            return dict([trial(case)])
        with ThreadPoolExecutor(workers) as pool:
            return dict(pool.map(trial,expected))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('build',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=4,
                        help='Concurrent simulations when checking the full eight-case panel')
    parser.add_argument('--case',help='Single serial trial, e.g. A+/A/-1 or off/B/1')
    parser.add_argument('--capture',type=Path,help='Save one verified 71-column JNI trial as a new NPZ')
    parser.add_argument('--baseline',type=Path,help='Compare all 69 live columns against saved hashes')
    parser.add_argument('--build-dense',action='store_true',
                        help='Build isolated host-only optimized indexed JNI in a fresh directory')
    args=parser.parse_args()
    if args.build_dense:
        if not args.case or not args.baseline or args.build.name!='specialized':
            parser.error('--build-dense requires --case, --baseline and a fresh path ending in specialized')
        from check_android_cmake_host import check
        args.build.parent.mkdir(parents=True,exist_ok=False)
        check(args.build.parent.resolve(),True,True,indexed=True,indexed_dense=True)
    baseline=json.loads(args.baseline.read_text()) if args.baseline else None
    out=run(args.build.resolve(strict=True),args.case,baseline,workers=args.workers,capture=args.capture)
    filename='live_frames.json' if not args.case else 'live_'+args.case.replace('/','_')+'.json'
    (args.build.parent/filename).write_text(json.dumps(out,indent=2))
