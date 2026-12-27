"""Separate odd and even components of reward contrasts under antennal exchange."""
import json

import numpy as np

from matched_replay import DEST, SWAP, ORDERS, GROUPS
from score_matched_replay import read, contrast, counts


def decompose(original, swapped):
    if original.shape != (6, 2, 2, 2, 2) or swapped.shape != original.shape:
        raise ValueError("expected complete seed/order/source/sign/output panel")
    x, y = (a.mean(axis=(1, 2, 3)) / 20 for a in (original, swapped))
    odd, even = (x-y)/2, (x+y)/2
    dominant = (np.abs(odd) > np.abs(even)).sum(axis=0)
    return dict(original=x.tolist(), swapped=y.tolist(), odd=odd.tolist(), even=even.tolist(),
                dominant=dominant.tolist(), supported=(dominant >= 5).tolist())


def main():
    original = np.empty((6, 2, 2, 2, 2), dtype=np.int64)
    swapped = np.empty_like(original)
    equivalent = 0
    changes = np.zeros(9, dtype=int)
    for s in range(6):
        for i, order in enumerate(ORDERS):
            for j, source in enumerate(GROUPS):
                for h, k in enumerate((-1, 1)):
                    x = read(s, order, source, k)
                    name = f"{s}-{order}-{source}-{k}.npz"
                    with np.load(DEST/name) as ref, np.load(SWAP/name) as test:
                        for key in ("graphs", "sizes"):
                            np.testing.assert_array_equal(test[key], ref[key])
                        c = test["concentration"]
                        np.testing.assert_array_equal(c, ref["concentration"][:, ::-1])
                        y = test["events"]
                    with np.load(DEST/f"{s}-{order}-{source}-{-k}.npz") as other:
                        if np.array_equal(c, other["concentration"]):
                            np.testing.assert_array_equal(y, other["events"])
                            equivalent += 1
                    changes += (x != y).any(axis=(0, 1))
                    for a, b in ((original, x), (swapped, y)):
                        a[s, i, j, h] = counts(contrast(b), k)[[2, 6]]
    result = decompose(original, swapped)
    result.update(columns=["steer", "cast_side"], identical_input_controls=equivalent,
                  histories_changed=changes.tolist())
    print(result)
    (SWAP/"report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
