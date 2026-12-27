"""Relate large natural bend peaks to stored A5 to A1 wave timing."""
from collections import Counter
from statistics import median

import numpy as np

from audit_turn_restart import ROOT, measurements


def phase(waves, peak):
    arrivals = [[int(t)-peak for t in seq if peak < t <= peak+5000] for seq in waves]
    possible = arrivals[0]
    wait = min(possible, default=5000)
    for seq in arrivals[1:]:
        possible = [t for t in seq if any(300 <= t-u <= 900 for u in possible)]
    return wait, bool(possible)


def main():
    rows = []
    for seed in range(6):
        with np.load(ROOT/f"crawl_v98/seed{seed}.npz") as z:
            waves = [z[f"spikes_A{i}"] for i in range(5, 0, -1)]
        for r in measurements(seed):
            t = round(r["peak_s"]*1000)
            if r["selection"] not in ("forward", "new_sweep") or t+5000 > 120000:
                continue
            rows.append((seed, t, r["selection"], *phase(waves, t)))
    overlaps = sum(s == z and abs(t-u) < 5000 for i, (s,t,*_) in enumerate(rows)
                   for z,u,*_ in rows[:i])
    print("overlapping pairs", overlaps)
    for group in ("forward", "new_sweep"):
        events = [r for r in rows if r[2] == group]
        print(group, len(events), Counter(r[0] for r in events),
              sum(r[-1] for r in events), median(r[-2] for r in events))


if __name__ == "__main__":
    main()
