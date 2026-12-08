"""Score step 37 (chemo_v15b) against its pre-registered criteria (docs/L1_MUJOCO_BODY_V1.md, step 37)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1] / "data/local/l1em_public_connectome/runs/control/mujoco_v1/chemo_v15b"


def main() -> int:
    # usage: score_chemo_v15b.py [RUN_DIR] [INTACT_JSON]  (defaults: chemo_v15b, intact.json)
    g = Path(sys.argv[1]) if len(sys.argv) > 1 else G
    intact = json.load(open(g / (sys.argv[2] if len(sys.argv) > 2 else "intact.json")))["runs"]
    off = {(r["seed"], r["start_bearing_deg"]): r for r in json.load(open(g / "gate_off.json"))["runs"]}
    print("seed bearing |  NI    late|b|  track  MDN/30s        cast        | gate-off NI  late|b|")
    for r in sorted(intact, key=lambda r: (r["start_bearing_deg"], r["seed"])):
        o = off.get((r["seed"], r["start_bearing_deg"]))
        print("%4d %6.0f  | %6.3f  %6.1f  %6.1f  %-14s %-12s | %s" % (
            r["seed"], r["start_bearing_deg"], r["navigation_index_1s"], r["late_abs_bearing_deg"], r["late_track_bearing_deg"],
            r["brain_mdn_per_30s"], "%d/%d" % (r["cast_spikes"]["left"], r["cast_spikes"]["right"]),
            "%6.3f  %6.1f" % (o["navigation_index_1s"], o["late_abs_bearing_deg"]) if o else "-"))
    h1_val = float(np.mean([r["navigation_index_1s"] for r in intact]))
    pairs = [(r, off[(r["seed"], r["start_bearing_deg"])]) for r in intact
             if r["start_bearing_deg"] != 0.0 and (r["seed"], r["start_bearing_deg"]) in off]
    p1_n = sum(a["navigation_index_1s"] > b["navigation_index_1s"] for a, b in pairs)
    non0 = [r for r in intact if r["start_bearing_deg"] != 0.0]
    l1_n = sum(r["late_abs_bearing_deg"] < 45.0 for r in non0)
    h1, p1, l1 = h1_val > 0.15, p1_n >= 5, l1_n >= 9
    by_b = {b: float(np.mean([r["navigation_index_1s"] for r in intact if r["start_bearing_deg"] == b])) for b in (0.0, 90.0, 180.0, 270.0)}
    off_mean = float(np.mean([r["navigation_index_1s"] for r in off.values()]))
    print("NI by bearing:", {int(k): round(v, 3) for k, v in by_b.items()}, " gate-off mean NI %.3f" % off_mean)
    print("H1 mean NI %.3f > 0.15: %s" % (h1_val, "PASS" if h1 else "FAIL"))
    print("P1 intact > gate-off in %d/%d non-0 pairs (need 5): %s" % (p1_n, len(pairs), "PASS" if p1 else "FAIL"))
    print("L1 late |bearing| < 45 in %d/%d non-0 runs (need 9): %s" % (l1_n, len(non0), "PASS" if l1 else "FAIL"))
    print("paired pass (P1 and L1): %s" % ("PASS" if p1 and l1 else "FAIL"))
    print("all three (H1 and P1 and L1; step 39 rule): %s" % ("PASS" if h1 and p1 and l1 else "FAIL"))
    up = [r["cast_spikes"]["left"] + r["cast_spikes"]["right"] for r in intact if r["start_bearing_deg"] == 0.0]
    down = [r["cast_spikes"]["left"] + r["cast_spikes"]["right"] for r in intact if r["start_bearing_deg"] == 180.0]
    print("cast spikes per run: 0 deg %s (mean %.0f), 180 deg %s (mean %.0f)" % (up, np.mean(up), down, np.mean(down)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
