"""Compare original and specialized tendons on two complete Step 98 head-touch trials."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_native_research import ROOT, build, verify
from check_native_touch import OUT, measure, protocol_fields, baseline
from run_brain_odor_navigation import BrainContext, make_larva


def check(exe, case):
    folder, seed, stimulus, ref = case
    raw = subprocess.check_output([exe, folder], input=stimulus)
    trace = np.frombuffer(raw, np.float64).reshape(40000, 46)
    row = measure(trace)
    if (round(row["backup_um"], 1) != ref["displacement_0_5s_um"]
            or round(row["resume_um"], 1) != ref["displacement_5_15s_um"]):
        raise ValueError(f"Python displacement mismatch seed {seed}")
    return dict(seed=seed, checked_ms=40000, exact_native=True, matches_saved_precision=True,
                trace_sha256=hashlib.sha256(raw).hexdigest(),
                stimulus_sha256=hashlib.sha256(stimulus).hexdigest(), **row)


def main():
    spec = baseline()
    p = spec["parameters"]
    ctx = BrainContext.load(spec["fit"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    cases = []
    for seed in (1, 5):
        folder = ROOT / f"data/local/research98/seed{seed}"
        i, job = next((i, j) for i, (kind, j) in enumerate(jobs)
                      if kind == "touch" and j[:2] == [seed, "head_touch"])
        ref = json.loads((OUT/f"{i}.json").read_text())
        if verify(folder)["seed"] != seed or ref["seed"] != seed or ref["condition"] != "head_touch":
            raise ValueError("Wrong seed or trial")
        fields = protocol_fields(job, make_larva(dict(p, seed=seed))[0].protocol, ctx)
        cases.append((folder, seed, (" ".join(map(str, fields))+"\n").encode(), ref))
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_tendon_touch", two_site_test=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(lambda c: check(exe, c), cases):
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
