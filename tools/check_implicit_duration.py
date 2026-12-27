"""One full-duration seed-0 closed loop using the two-site and implicitfast specializations."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

from check_native_research import ROOT, build, compare_trace, verify
from export_research_bundle import digest


def summarize(seconds):
    durations = np.asarray(seconds, dtype=np.float64)
    if durations.shape != (120,) or not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("Expected 120 positive wall times")
    windows = durations.reshape(12, 10).sum(axis=1)
    total = float(durations.sum())
    return dict(wall_s=total, realtime=120 / total, windows_10s_wall_s=windows.tolist(),
                windows_10s_realtime=(10 / windows).tolist(),
                realtime_windows=int(np.count_nonzero(windows <= 10)),
                one_second_wall_p50_p95_s=np.percentile(durations, [50, 95]).tolist())


def main():
    folder = ROOT / "data/local/research98/seed0"
    spec = verify(folder)
    manifest = digest(folder / "manifest.json")
    if manifest != "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f":
        raise ValueError("Expected the verified original seed 0 research bundle")
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_implicit_duration", implicit_test=True)
        result = subprocess.run([exe, folder], capture_output=True, check=True)
    seconds = list(map(float, result.stderr.splitlines()))
    trace = np.frombuffer(result.stdout, np.float64).reshape(120000, 46)
    ref_file = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz"
    with np.load(ref_file) as ref:
        parity = compare_trace(trace, ref)
    prefix = hashlib.sha256(trace[:10000].tobytes()).hexdigest()
    exact_prefix = prefix == "2d8eedad8e7271e3c8ebb0aeec706e236a7073d2e0aae0a6f20eed4b9cfc0f28"
    print(json.dumps(dict(seed=0, platform=platform.platform(), manifest=manifest,
                          reference_sha256=digest(ref_file), trace_sha256=hashlib.sha256(result.stdout).hexdigest(),
                          parity=parity, exact_10s_prefix=exact_prefix, events=trace[:, 39:].sum(axis=0).tolist(),
                          **summarize(seconds), seconds=seconds), indent=2))
    if not parity["exact"] or not exact_prefix or verify(folder) != spec:
        raise ValueError("Trial divergence or bundle changed")


if __name__ == "__main__":
    main()
