"""One-worker host replay of the twelve original learning-off odor-A probes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from check_native_preference import odor_a_references
from check_native_research import build, displacement_y_um
from export_mobile_brain import export_channels
from export_research_bundle import ROOT, verify
from oraclarva.body3d import Vec3
from oraclarva.steering import PlanarLinearField
from run_track_b import OUT, learned, research_baseline, setup


def measure(c, drive):
    def histogram(mask):
        return np.bincount(mask.sum(axis=1), minlength=3).tolist()

    low, high = c == 0., c == 1.
    both = (low | high).all(axis=1)
    return dict(field_ms=histogram(low | high), rate_ms=histogram(drive * 48000. * .1 / 1000. >= 1.),
                low_ms=low.sum(axis=0).tolist(), high_ms=high.sum(axis=0).tolist(),
                both_low_high_opposite_ms=[int(low.all(axis=1).sum()), int(high.all(axis=1).sum()),
                                           int((both & (c[:, 0] != c[:, 1])).sum())],
                dose_s=(c.sum(axis=0) * .001).tolist())


def validate(raw, gy, expected):
    data = np.frombuffer(raw, dtype=np.float64)
    if data.size != 20000 * 6 + 46 or not np.isfinite(data).all():
        raise ValueError("Invalid host output")
    trial = data[:-46].reshape(-1, 6)
    y = displacement_y_um(data[-46:].reshape(1, 46))
    if y != expected:
        raise ValueError(f"Displacement mismatch {y} vs {expected}")
    field = PlanarLinearField(baseline=.5, gradient_y_per_m=gy)
    c = np.array([[field.sample(Vec3(0., v, 0.), i * .001) for v in row[:2]]
                  for i, row in enumerate(trial)])
    np.testing.assert_array_equal(c, trial[:, 2:4])
    adapted = c[0].copy()
    drive = np.empty_like(c)
    for i, sample in enumerate(c):
        adapted += .001 * (sample - adapted)
        drive[i] = sample - adapted
    np.testing.assert_array_equal(drive, trial[:, 4:6])
    return dict(y_um=y, **measure(c, drive))


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    p = ref["parameters"]
    research_baseline.verify_fit(ROOT / ref["fit"])
    if p["transducer_hz"] != 48000. or p["transducer_kw"] != dict(beta=1., tau_s=1., inhibition_scale=.05, log_c0=None):
        raise ValueError("Expected Step 98 linear transducer")
    setup(ROOT / ref["fit"], p)
    state = learned._C
    ctx = SimpleNamespace(state={"odor_left": state["a_left"], "odor_right": state["a_right"]},
                          groups=state["ctx"].groups)
    if any(len(ids) != 3 for ids in ctx.state.values()):
        raise ValueError("Expected three ORNs on each side")
    dest = OUT.parent / "odor_exposure98"
    dest.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        exe = build(work, driver="research_odor_exposure")
        for seed in range(6):
            folder = ROOT / "data/local/research98" / f"seed{seed}"
            spec = verify(folder)
            if spec["seed"] != seed:
                raise ValueError("Seed mismatch")
            for name in spec["files"]:
                if name != "brain.orn":
                    shutil.copyfile(folder / name, work / name)
            # The learning-off weights are the original network; only replace the odor groups.
            export_channels(work / "brain.orn", ctx, state["steer"], p, seed)
            expected = odor_a_references(OUT, seed, "A+", "learning_off")
            if expected != odor_a_references(OUT, seed, "B+", "learning_off"):
                raise ValueError("Learning-off references disagree")
            for direction, gy in (("plus_y", 5000), ("minus_y", -5000)):
                raw = subprocess.check_output([exe, work, str(gy)])
                row = dict(seed=seed, gy=gy, **validate(raw, gy, expected[direction]))
                rows.append(row)
                print(seed, gy, row["field_ms"], flush=True)
                (dest / "trials.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
