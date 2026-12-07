"""Bend capacity of the MuJoCo body vs bending stiffness (docs/L1_MUJOCO_BODY_V1.md, step 11).

Pre-registered 2026-12-07, before any run of this script:

Bending stiffness is the one unmeasured mechanical term. Muscle force and
compression stiffness are already fixed by the L1 axial calibration (steps 2
and 7). L1 larvae spend about 30% of frames bent >= 30 deg (Almeida-Carvalho
2017), and first head sweeps are 53-57 deg (L2, Lahiri 2011). The current
derived stiffness (0.46 k1 r^2) caps a full one-sided A1-A3 contraction at 26 deg.

Probe (body only): full left activation of the given segments for 2 s from
rest; bend = head-midpoint vs midpoint-tail angle.
Grid: bend_stiffness_scale in {0.46, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05}.
Pick: the largest scale (smallest change) whose A1-A3 capacity is >= 57 deg,
the upper L2 sweep. A lower bound, not a point estimate.
Report: T2-A3 capacity (thoracic homolog option), the L1-kinetics stride
(step 7 drive) and the A1-A6 shortening rates at the pick, so that straight
crawling is checked against its calibration.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALES = (0.46, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05)


def capacity(job):
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tools"))
    from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: PLC0415
    from run_brain_cast import body_bend_deg  # noqa: PLC0415

    scale, segments = job
    thoracic = tuple(s for s in segments if s.startswith("T"))
    body = MujocoLarvaBody(params=MujocoBodyParameters(bend_stiffness_scale=scale, thoracic_homolog_segments=thoracic))
    for _ in range(100):
        body.step(1e-3)
    ids = [f.fiber_id for f in body.fibers if not f.inert and f.side == "left" and f.fiber_id.split(":")[0] in segments]
    body.set_fiber_activations({i: 1.0 for i in ids})
    for _ in range(2000):
        body.step(1e-3)
    return {"scale": scale, "segments": list(segments), "bend_deg": abs(body_bend_deg((body.node_positions_m() * 1e6).tolist()))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/mujoco_body/calib_bend.json")
    args = parser.parse_args(argv)
    abd = ("A1", "A2", "A3")
    thor = ("T2", "T3", "A1", "A2", "A3")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(capacity, [(s, seg) for s in SCALES for seg in (abd, thor)]))
    eligible = [r["scale"] for r in rows if r["segments"] == list(abd) and r["bend_deg"] >= 57.0]
    pick = max(eligible) if eligible else None
    report = {"rows": rows, "pick": pick}
    for r in rows:
        print("scale %.2f %-14s bend %.1f" % (r["scale"], ",".join(r["segments"]), r["bend_deg"]))
    print("pick", pick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
