"""Step 98 paired behavioral pilot. Run from repository root."""
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import run_learned_navigation as learned
import run_brain_chemotaxis as chemo
import run_brain_touch_mujoco as touch
from oraclarva import research_baseline

ROOT = Path("data/local/l1em_public_connectome/runs/control/mujoco_v1")
OUT = ROOT / "track_b98"
SEEDS = range(6)


def jobs(p):
    learn = [(training, (s, g, direction, dict(p, duration_s=20., gradient=5000., training=training)))
             for training in ("paired", "fictive_punishment", "learning_off")
             for s in SEEDS for g in ("A+", "B+") for direction in ("plus_y", "minus_y")]
    touch_jobs = [("touch", (s, c, dict(p, duration_s=40., touch_at=12., touch_s=.5, touch_hz=150.,
                                         backup_window_s=10., resume_window_s=15.)))
                  for s in SEEDS for c in ("head_touch", "spontaneous", "head_touch_mdn_lesion")]
    chemo_jobs = [("chemo", (s, b, dict(p, gradient=100., turn_gap_s=2.)))
                  for s in SEEDS for b in (90., 270., 180., 0.)]
    off = json.loads(json.dumps(p))
    off["cast_overrides"]["cast_generator"]["gate_current_a"] = 0.
    off_jobs = [("gate_off", (s, b, dict(off, gradient=100., turn_gap_s=2.)))
                for s in range(2) for b in (90., 270., 180., 0.)]
    return [*learn[:2], touch_jobs[0], chemo_jobs[0], *learn[2:4], *learn[24:28], *learn[48:52],
            *touch_jobs[1:3], *learn[4:24], *learn[28:48], *learn[52:], *touch_jobs[3:], *chemo_jobs[1:], *off_jobs]


def setup(fit, p):
    learned._setup(fit, p["bg_hz"], p["bg_mv"], .002, 8., learned.cond.ODOR_A, learned.cond.ODOR_B,
                   p["pdm_input_gain"])
    for runner in (touch, chemo):
        runner._C.update(ctx=learned._C["ctx"], steer=learned._C["steer"])


def run(job):
    name, args = job
    runner = {"touch": touch, "chemo": chemo, "gate_off": chemo}.get(name, learned)
    return runner.run_one(args)


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    source = json.loads((ROOT / "crawl_v98.json").read_text())
    p = source["parameters"]
    p.pop("trace_dir", None)
    research_baseline.verify_fit(source["fit"])
    differences = research_baseline.compare(p)
    if differences:
        raise ValueError(f"Expected the Step 98 configuration, got changes in {differences}")
    OUT.mkdir(exist_ok=True)
    plan = jobs(p)
    manifest = json.dumps(dict(fit=source["fit"], eta=.002, da_threshold=8., jobs=plan), indent=2)
    path = OUT / "manifest.json"
    if path.exists() and path.read_text() != manifest:
        raise RuntimeError("Output directory belongs to a different protocol")
    path.write_text(manifest)
    with ProcessPoolExecutor(4, initializer=setup, initargs=(source["fit"], p)) as pool:
        pending = {pool.submit(run, job): i for i, job in enumerate(plan) if not (OUT / f"{i}.json").exists()}
        for future in as_completed(pending):
            i = pending[future]
            tmp = OUT / f"{i}.tmp"
            tmp.write_text(json.dumps(future.result(), indent=2))
            tmp.replace(OUT / f"{i}.json")
            print(i, *plan[i][:-1], plan[i][1][:-1], flush=True)


if __name__ == "__main__":
    main()
