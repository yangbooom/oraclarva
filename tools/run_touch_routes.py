"""Disentangle sensory routes using the Step 98 head-touch schedule."""
from concurrent.futures import ProcessPoolExecutor
import json
import os

import run_brain_touch_mujoco as touch
from run_track_b import ROOT, jobs
from oraclarva.research_baseline import baseline, verify_fit


def route_jobs():
    plan = jobs(baseline()["parameters"])
    return [(s, route, p) for name, (s, *args, p) in plan
            if name == "touch" and args == ["head_touch"]
            for route in ("brain_touch_only", "cord_touch_only")]


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = baseline()
    verify_fit(ref["fit"])
    p = ref["parameters"]
    plan = route_jobs()
    out = ROOT / "touch_routes98.json"
    if out.exists():
        raise FileExistsError(out)
    init = (ref["fit"], p["bg_hz"], p["bg_mv"], p["pdm_input_gain"])
    with ProcessPoolExecutor(1, initializer=touch._setup, initargs=init) as pool:
        rows = touch.nav.run_jobs(pool, touch.run_one, plan, out)
    report = dict(reference=ref, jobs=plan, runs=rows, summary=touch.summarize(rows))
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
