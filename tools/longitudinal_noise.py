"""Limit crossed detector histories to the earliest actual first cast."""
import subprocess
import tempfile

from first_cast_noise import fixtures, build
from matched_longitudinal import DEST, ARMS, ORDERS, ix, graph_for, np, json
from verify_matched_movement import stats


def contrasts(times, seed):
    if times.shape != (3, 2, 6) or np.any((times < -1) | (times >= 20000)):
        raise ValueError("expected arm by gradient by noise")
    t = np.where(times < 0, 20000, times)
    actual = t[:, :, seed]
    limit = min(20000, int(actual.min())+1)
    early = np.minimum(t, limit).mean(axis=2)
    def diff(a):
        v = a[:, 0]-a[:, 1]
        return (v[0]-v[1:]).tolist()
    return dict(limit=limit, actual=diff(actual), early=diff(early))


def main():
    paths = fixtures()
    rows = []
    assert ARMS == ("B+", "A+", "omit")
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(tmp)
        for s in range(6):
            for order in ORDERS:
                times = np.empty((3, 2, 6), dtype=int)
                for i, a in enumerate(ARMS):
                    for j, k in enumerate((-1, 1)):
                        with np.load(DEST/f"{s}-{order}-{a}-{k}.npz") as z:
                            assert z["graph"].item() == ix.base.digest(graph_for(s, order, a))
                            assert z["gx"].item() == 5000*k
                            x = z["trace"][:, 46:]
                        np.testing.assert_array_equal(x, x.astype(np.int64))
                        raw = subprocess.check_output([exe, str(s), *paths], input=x.astype(np.int64).tobytes())
                        times[i, j] = np.fromstring(raw.decode(), dtype=int, sep=" ").reshape(6, 2)[:, 0]
                rows.append(dict(seed=s, order=order, **contrasts(times, s), times=times.tolist()))
    result = {key: [stats(v) for v in np.array([r[key] for r in rows]).reshape(6, 2, 2).transpose(2, 0, 1)]
              for key in ("actual", "early")}
    print(result)
    (DEST/"noise_latency.json").write_text(json.dumps(dict(metrics=result, rows=rows), indent=2))


if __name__ == "__main__":
    main()
