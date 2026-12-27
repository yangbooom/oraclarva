"""Verify the matched first-bend control, including non-responding seeds."""
import json
import numpy as np

from matched_replay import GROUPS, ORDERS, SOURCE, DEST
from steering_bend import OUT, bend


def summarize(rows):
    keys = {(s, o, a, k) for s in range(6) for o in ORDERS for a in GROUPS for k in (-1, 1)}
    if len(rows) != len(keys) or {(r["seed"], r["order"], r["arm"], r["sign"]) for r in rows} != keys:
        raise ValueError("incomplete panel")
    result = []
    for s in range(6):
        active = [r for r in rows if r["seed"] == s and r["original"]]
        flips = sum(r["original"] == -r["swapped"] for r in active)
        result.append(dict(seed=s, bends=len(active), flips=flips,
                           lost=sum(not r["swapped"] for r in active),
                           majority=2*flips > len(active)))
    return dict(seeds=result, supported=sum(r["majority"] for r in result) >= 5)


def main():
    rows = json.loads((OUT/"report.json").read_text())
    prefix = json.loads((DEST/"steering_prefix.json").read_text())
    detector_pairs = []
    for r, ref in zip(rows, prefix, strict=True):
        assert all(r[key] == v for key, v in ref.items())
        name = "{seed}-{order}-{arm}-{sign}.npz".format(**r)
        with np.load(SOURCE/name) as z:
            x = z["trace"]
        assert bend(x) == (r["bend_ms"], r["original"])
        with np.load(DEST/name) as z:
            detector = z["events"][:, GROUPS.index(r["arm"]), 5:7]
        np.testing.assert_array_equal(detector.any(axis=1), x[:, 45])
        ticks = np.flatnonzero(detector.any(axis=1))
        first = detector[ticks[0]].tolist() if len(ticks) else [0, 0]
        detector_pairs.append([*first, r["original"], r["swapped"]])
        n = r["control"]
        assert r["rerun"] == (0 <= n < (r["bend_ms"] or 20000))
        if r["rerun"]:
            with np.load(OUT/name) as z:
                y = z["trace"]
            assert y.shape == (r["swapped_ms"] or 20000, 46)
            np.testing.assert_array_equal(y[:n], x[:n])
        else:
            y = x
        assert bend(y) == (r["swapped_ms"], r["swapped"])
    report = summarize(rows)
    from collections import Counter
    report["first_detector_original_swapped"] = [
        [*key, count] for key, count in sorted(Counter(map(tuple, detector_pairs)).items())]
    print(report)
    (OUT/"score.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
