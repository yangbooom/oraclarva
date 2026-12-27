"""Distinguish persistent lateral translation from within-wave reversals."""
import json
import numpy as np
from propulsion_phase import DEST


def lateral(xy):
    axis = xy[:-1,5] - xy[:-1,7]
    norm = np.linalg.norm(axis, axis=1)
    if np.any(norm == 0):
        raise ValueError('undefined tangent')
    delta = np.diff(xy[:,6], axis=0)*1e6
    return np.r_[0., (axis[:,0]*delta[:,1]-axis[:,1]*delta[:,0])/norm]


def split(steps):
    net = abs(steps.sum())
    return np.array([net, abs(steps).sum()-net])


def compare(steps, rows):
    groups = [[], []]
    for r in rows:
        t = sum(p['period'] for p in r['parts'][3:])
        b = r['end']
        groups[int(r['overlap'])].append((t, split(steps[b-t:b])))
    def summarize(group):
        if not group:
            raise ValueError('empty group')
        time = sum(t for t, _ in group)
        return time/len(group), sum(d for _, d in group)/time
    (tc, vc), (ts, vs) = map(summarize, groups)
    return (tc+ts)/2*(vs-vc)


if __name__ == '__main__':
    pairs = {}
    for rec in json.loads((DEST/'propulsion.json').read_text())['records']:
        s, k = rec['seed'], rec['sign']
        with np.load(DEST/f'{s}_{k}.npz') as z:
            steps = lateral(z['trace'][:,:39].reshape(-1,13,3)[:,:,:2])
        pairs[s,k] = compare(steps, rec['rows'])
    seeds = np.array([(pairs[s,-1]+pairs[s,1])/2 for s in range(6)])
    means = seeds.mean(axis=0)
    wins = [sum(int(row[i]>max(0,row[1-i])) for row in seeds) for i in range(2)]
    print(seeds, means, wins)
    (DEST/'transverse.json').write_text(json.dumps(dict(seeds=seeds.tolist(), mean=means.tolist(), wins=wins)))
