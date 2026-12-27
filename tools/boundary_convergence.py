"""Conditional A5 first crossing under fixed conductance and held 1 ms inputs."""
from score_boundary_loop import DEST, inputs, np, json, a5_voltage

ROOT = DEST.parent/"boundary_conductance98"


def updates(excitation, inhibition, reversal, divisions):
    # Per ms, v in mV relative to rest. A 1 nA inhibitory input represents
    # 100 nS regardless of reversal. Leak is explicit in the split method.
    g = .5*inhibition
    drive = 5.*excitation + g*(reversal+65.)
    if divisions == 0:
        rate = .05+g
        return np.exp(-rate), -np.expm1(-rate)*drive/rate
    if divisions < 0:
        raise ValueError("invalid subdivision")
    decay = ((divisions-.05)/(divisions+g))**divisions
    return decay, (1.-decay)*drive/(.05+g)


def crossings(a, b, spikes):
    # Each window is independent. Stop on the first disagreement, and only
    # resume at the next recorded reset plus its two refractory ticks.
    failures = []
    start = 0
    for end in [*np.flatnonzero(spikes), len(spikes)]:
        v = 0.
        for t in range(start, min(end+1, len(spikes))):
            v = v*a[t]+b[t]
            if v>=15:
                if t!=end:
                    failures.append([int(t),"early"])
                break
        else:
            if end < len(spikes):
                failures.append([int(end),"miss"])
        start = end+3
    return failures


def measure(y, b):
    v = a5_voltage(y,b,conductance=True)
    z = y[:,[18,9,17,43,25,23,10]].astype(float)
    z[:,3] = b[:,2:4,0].sum(axis=1)
    currents = inputs(z)
    exc = currents[:,0]
    inh = -currents[:,[1,3,4]].sum(axis=1)
    out = {}
    for e, n in [(-75,k) for k in (1,2,4,8,0)] + [(-70,0),(-80,0)]:
        a, bias = updates(exc, inh, e, n)
        out[f"{e}/{n}"] = crossings(a,bias,y[:,17])
    assert not out["-75/1"]
    return dict(spikes=int((v>=15).sum()), failures=out)


if __name__ == "__main__":
    rows = []
    for s in range(6):
        with np.load(ROOT/f"{s}.npz") as z:
            rows.append(measure(z["events"],z["boundary"]))
    print(sum(r["spikes"] for r in rows),
          {k:sum(len(r["failures"][k]) for r in rows) for k in rows[0]["failures"]})
    (ROOT/"convergence.json").write_text(json.dumps(rows,indent=2))
