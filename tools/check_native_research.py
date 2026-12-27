"""Build a host-only research loop and check it against an unmodified Step 98 trace."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from export_research_bundle import ROOT, verify


def displacement_y_um(trace):
    # Step 98 starts at y=0. Match the Python ordered scalar sum.
    return sum(map(float, trace[-1, 1:39:3])) / 13 * 1e6


def compare_trace(trace, reference):
    n = len(trace)
    if not n or trace.shape != (n, 46) or not np.isfinite(trace).all():
        raise ValueError("Invalid native trajectory")
    xy = trace[::10, :39].reshape(-1, 13, 3)[:, :, :2]
    xy = (xy * 1e6).astype(np.float32)
    original = reference["nodes_um"][:len(xy)]
    if original.shape != xy.shape:
        raise ValueError("Reference shorter than native trajectory")
    error = np.max(np.abs(xy - original), axis=(1, 2))
    poses = np.flatnonzero(error)
    differences = {}
    for k, key in enumerate([f"spikes_A{i}" for i in range(1, 7)] + ["casts"]):
        events = set(np.flatnonzero(trace[:, 39+k]).tolist())
        expected = {int(t) for t in reference[key] if t < n}
        if events != expected:
            differences[key] = min(events ^ expected)
    return dict(steps=n, first_pose_ms=int(poses[0])*10 if poses.size else None,
                max_error_um=float(error.max()), first_event_ms=min(differences.values(), default=None),
                mismatched_channels=differences, exact=not poses.size and not differences)


def build(directory, profile=False, single_tree=False, driver='research_host', counter=False, thin=False, null_torque_test=False, vertical_force_test=False, two_site_test=False, fused_test=False, direct_test=False, implicit_test=False, actuation_test=False, dense_derivative=False, odor_cut=False, zero_rows=False):
    import mujoco
    home = Path(mujoco.__file__).parent
    lib = next(iter(sorted([*home.glob("libmujoco.*dylib"), *home.glob("libmujoco.so*")])))
    if sys.platform == "darwin":
        target = directory / "mujoco.framework/Versions/A"
        target.mkdir(parents=True, exist_ok=True)
        link = target / lib.name
        if not link.exists():
            link.symlink_to(lib)
    exe = directory / "research_host"
    sources = ["lif_core", "mobile_brain", "mobile_plasticity", "mobile_cast", "mobile_muscles", "mobile_mujoco", driver]
    flags = ["-DORACLARVA_PROBE_COUNTER"] if counter else []
    if zero_rows:
        flags.append("-DORACLARVA_TEST_ZERO_ROWS")
        dense_derivative=True
    if dense_derivative:
        flags.append("-DORACLARVA_TEST_DENSE_DERIVATIVE")
        actuation_test=True
    if actuation_test:
        flags.append("-DORACLARVA_TEST_ACTUATION")
        implicit_test=True
    if implicit_test:
        flags.append("-DORACLARVA_TEST_IMPLICIT")
        two_site_test=True
    if direct_test:
        flags.append("-DORACLARVA_TEST_DIRECT_TENDON")
        fused_test=True
    if fused_test:
        flags.append("-DORACLARVA_TEST_FUSED_TENDON")
    if two_site_test or fused_test:
        flags.append("-DORACLARVA_TEST_TWO_SITE")
    if vertical_force_test:
        flags.append("-DORACLARVA_TEST_VERTICAL_FORCE")
    if null_torque_test:
        flags.append("-DORACLARVA_TEST_NULL_TORQUE")
    if odor_cut:
        if not thin or not counter:
            raise ValueError("odor cut requires indexed thinning")
        flags.append("-DORACLARVA_ODOR_CUT")
    if thin:
        if not counter:
            raise ValueError("Thinning requires counter draws")
        flags.append("-DORACLARVA_PROBE_THIN")
    if profile:
        flags.append("-DORACLARVA_PROFILE_MUJOCO")
    if single_tree:
        flags.append("-DORACLARVA_SINGLE_TREE")
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", *flags, "-I", home/"include", *(ROOT/f"native/{s}.cpp" for s in sources),
                    lib, f"-Wl,-rpath,{home}", f"-Wl,-rpath,{directory}", "-o", exe], check=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--single-tree", action="store_true")
    args = parser.parse_args()
    spec = verify(args.bundle)
    if not 1 <= args.steps <= 120000:
        parser.error("Select a prefix of 1–120000 ms")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), args.profile, args.single_tree)
        if args.build_only:
            return
        output = subprocess.check_output([exe, args.bundle, str(args.steps)])
    trace = np.frombuffer(output, dtype=np.float64).reshape(args.steps, 46)
    base = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
    with np.load(base / f"seed{spec['seed']}.npz") as z:
        result = compare_trace(trace, z)
    print(json.dumps(result))
    if not result["exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
