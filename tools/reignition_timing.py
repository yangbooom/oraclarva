"""Post-hoc overlap audit. No change to the A1-delimited wave definition."""
import json
import numpy as np
from score_reignition import load, ROOT, DEST


def ranks(events):
    times = [np.flatnonzero(events[12000:,i])+12000 for i in range(25,31)]
    if len(set(map(len,times)))!=1:
        return None
    return np.column_stack(times).tolist()


def describe(seed,mode):
    trace,events = load(seed,mode)
    cfg = (ROOT/f'data/local/research98/seed{seed}/axial.feedback').read_text().splitlines()
    rest = float(cfg[1].split()[5])
    threshold,gain = map(float,cfg[4].split()[:2])
    xyz = trace[:,:39].reshape(-1,13,3)
    lengths = np.linalg.norm(xyz[:,9]-xyz[:,10],axis=1)
    # trace[t-1] is the position entering step t.
    rates = np.r_[np.nan,np.nan,np.diff(lengths)/(.001*rest)]
    high = rates >= threshold+1/gain
    times = np.flatnonzero(events[:,11]).tolist()
    chains = ranks(events)
    return dict(seed=seed,mode=mode,chains=chains,
                lags=None if chains is None else [np.diff(w).tolist() for w in chains],
                recovery=times,rate=rates[times].tolist(),pre_ms=int(high[11900:12000].sum()),
                initial_ms=int(high[12000:12007].sum()))


if __name__=='__main__':
    data=[describe(s,m) for s in range(6) for m in ('original','cut')]
    (DEST/'timing.json').write_text(json.dumps(data,indent=2))
    for r in data:
        print(r['seed'],r['mode'],r['chains'],r['recovery'],r['rate'],r['pre_ms'],r['initial_ms'])
