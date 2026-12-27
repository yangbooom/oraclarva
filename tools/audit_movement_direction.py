"""Time-resolved odor A contrast in already saved movement_timing98 trials."""
import json

import numpy as np

from audit_movement_exposure import DEST, concentrations


def report():
    rows, silent = [], []
    for seed in range(6):
        ref = json.loads((DEST.parent / "order_movement98" / f"{seed}.json").read_text())
        y = {}
        for sign in (1, -1):
            pair = []
            for group in ("A+", "B+"):
                with np.load(DEST / f"{seed}-{group}-{sign}.npz") as saved:
                    a = saved["trace"]
                c = concentrations(a, sign, .08449999999999999 / 1000)
                pair.append(a)
                center = np.array([sum(map(float, row)) / 13 * 1e6 for row in a[999::1000, 1:39:3]])
                y[group, sign] = center
                expected, = [r["y_um"] for r in ref["rows"] if
                             (r["odor"], r["group"], r["sign"]) == ("A", group, sign)]
                np.testing.assert_equal(center[-1], expected)
            if np.array_equal(*pair):
                adapted = c[0].copy()
                peak = 0.
                for sample in c:
                    adapted += .001 * (sample - adapted)
                    peak = max(peak, float(np.max(np.abs(sample - adapted))))
                silent.append(dict(seed=seed, sign=sign, dn=a[:, 46:51].sum(0).tolist(),
                                   casts=int(a[:, 45].sum()), waves=a[:, 39:45].sum(0).tolist(),
                                   max_abs_y_m=float(np.abs(a[:, 1:39:3]).max()),
                                   peak_abs_drive=peak, c_range=np.ptp(c, axis=0).tolist()))
        plus = y["A+", 1] - y["B+", 1]
        minus = y["B+", -1] - y["A+", -1]
        score = plus + minus
        np.testing.assert_allclose(score[-1], ref["score"]["A"], atol=1e-10, rtol=0)
        for i in range(20):
            rows.append(dict(seed=seed, second=i+1, plus_um=plus[i], minus_um=minus[i],
                             A_um=score[i], **{f"{g}_{s}": v[i] for (g,s),v in y.items()}))
    summary = []
    for t in range(1,21):
        block = [r for r in rows if r["second"] == t]
        summary.append(dict(second=t, signs="".join("+" if r["A_um"] > 0 else
                            "-" if r["A_um"] < 0 else "0" for r in block),
                            **{k: np.mean([r[k] for r in block]) for k in block[0]
                               if k not in ("seed","second")}))
    return dict(summary=summary, identical_pairs=silent, rows=rows)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
