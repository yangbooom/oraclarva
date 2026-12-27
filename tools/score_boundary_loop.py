"""Check all new boundary deliveries against the reconstructed axial membrane."""
from scipy.signal import lfilter

from boundary_loop import SOURCE, DEST, score, np, json
from longitudinal_a5 import inputs
from touch_reignition import DEST as REFERENCE


def a5_voltage(y, b, *, conductance=False):
    if y[:,[3,43]].any():
        raise ValueError("duplicate posterior pathway")
    z = y[:,[18,9,17,43,25,23,10]].astype(float)
    z[:,3] = b[:,2:4,0].sum(1)
    terms = inputs(z)
    terms[:,2] = 0  # 25 is a gate clock only, not a short synapse
    current = terms.sum(axis=1)
    v = np.zeros(len(y))
    if conductance:
        denominator = 1.-.5*terms[:,1:].sum(axis=1)
        ready = 0
        for t in range(len(y)):
            if t < ready:
                continue
            before = v[t-1] if t > ready else 0.
            v[t] = (.95*before+5*current[t])/denominator[t]
            if v[t] >= 15:
                ready = t+3
        np.testing.assert_array_equal(v >= 15, y[:,17])
        assert v.min() >= -10
        return v
    start = 0
    for end in [*np.flatnonzero(y[:,17]),len(y)-1]:
        if start <= end:
            v[start:end+1] = lfilter([5.],[1.,-.95],current[start:end+1])
        start = end+3
    np.testing.assert_array_equal(v >= 15, y[:,17])
    return v


def main(conductance=False):
    dest = DEST.parent/"boundary_conductance98" if conductance else DEST
    reported = json.loads((dest/"report.json").read_text())
    result = []
    for s in range(6):
        with np.load(SOURCE/f"{s}.npz") as z:
            trials = z["trace"]
        with np.load(dest/f"{s}.npz") as z:
            x, y, b = z["trace"], z["events"], z["boundary"]
        with np.load(REFERENCE/f"{s}_original.npz") as z:
            base = score(z["trace"], z["events"])
        np.testing.assert_array_equal(trials[:,0], b[12000:27000])
        intact, cut = trials[:,:,2:4], trials[:,:,4:]
        if not trials[:,:,:2,0].any():
            np.testing.assert_array_equal(intact, cut)
        v = a5_voltage(y, b, conductance=conductance)
        if conductance:
            with np.load(DEST/f"{s}.npz") as z:
                base = score(z["trace"],z["events"])
                np.testing.assert_array_equal(z["boundary"],b)
            r, = [item for item in reported if item["seed"] == s]
            assert -75 <= r["min_mv"] <= v.min()-65+1e-8
            assert all(r[k] == val for k,val in score(x,y).items())
        row = dict(seed=s, baseline=base, candidate=score(x,y), minimum_mv=float(v.min()-65),
                   a08_events=trials[:,:,:2,0].sum((0,2)).tolist(),
                   pair_touch=intact[:500,:,:,0].sum((0,2)).tolist(),
                   pair_post=intact[500:,:,:,0].sum((0,2)).tolist(),
                   pair_cut_delta=(intact[...,0]-cut[...,0]).sum((0,2)).tolist())
        result.append(row)
    summary = {key:{m:sum(r[key][m] for r in result) for m in ("retreat","success","mdn","a5")}
               for key in ("baseline","candidate")}
    print(summary)
    print([round(r["minimum_mv"],2) for r in result])
    (dest/"verified.json").write_text(json.dumps(dict(summary=summary,rows=result),indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conductance", action="store_true")
    main(parser.parse_args().conductance)
