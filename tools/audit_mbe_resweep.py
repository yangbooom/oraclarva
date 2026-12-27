"""Count intervening detector ticks in already classified physical resweeps only."""
from collections import Counter
import json
import numpy as np
from mbe_accept import ROOT, read


def main():
    panel = json.loads((ROOT / "accept.json").read_text())
    assert len(panel) == 192
    rows = {}
    for tag, r in panel.items():
        if r["status"] != "resweep":
            continue
        seed, order, event, odor, suffix = tag.split("-", 4)
        sign, src = map(int, suffix.rsplit("-", 1))
        assert read(int(seed), order, int(event), src, odor, sign) == (tag, r)
        with np.load(ROOT / f"{tag}.npz") as z:
            active = z["events"][:, src, 5:7].any(axis=1)
        peak, second = r["peak"], r["finish"]
        assert 0 <= peak < second < len(active)
        rows[tag] = dict(seed=int(seed), source=src, odor=odor, exposure=r["sign"],
                         interval_ms=second-peak, strictly_between=int(active[peak+1:second].sum()),
                         at_peak=int(active[peak]), at_second=int(active[second]))
    assert len(rows)==98
    for key in ("source", "odor", "exposure", "seed"):
        print(key, Counter((r[key], r["strictly_between"]==0) for r in rows.values()))
    for ends in ((), ("at_peak",), ("at_second",), ("at_peak","at_second")):
        print(ends, sum(not (r["strictly_between"] + sum(r[k] for k in ends)) for r in rows.values()))
    print("ticks",Counter(r["strictly_between"] for r in rows.values()))
    (ROOT / "resweep_detector.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
