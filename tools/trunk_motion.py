"""Resolve late-wave progression into path length and two signed corrections."""
import json
import numpy as np
from propulsion_phase import DEST


def components(xy, node):
    def project(axis):
        norm = np.linalg.norm(axis, axis=1)
        if np.any(norm == 0):
            raise ValueError('undefined axis')
        return np.einsum('ij,ij->i', delta, axis) / norm

    delta = np.diff(xy[:, node], axis=0) * 1e6
    path = np.linalg.norm(delta, axis=1)
    local = project(xy[:-1, node-1] - xy[:-1, node+1])
    rear = project(xy[:-1, 6] - xy[:-1, 12])
    return np.vstack((np.zeros(4), np.column_stack((path, abs(local)-path, 2*np.minimum(local,0), rear-local))))


def rates(xy, rows, node):
    steps = components(xy, node)
    groups = [[], []]
    for r in rows:
        b = r['end']
        a = b - sum(p['period'] for p in r['parts'][3:])
        groups[int(r['overlap'])].append((b-a, steps[a:b].sum(axis=0)))
    if not all(groups):
        raise ValueError('incomplete contrast')
    times = [sum(t for t, _ in g) for g in groups]
    v = [sum(d for _, d in g)/t for t, g in zip(times, groups)]
    return (v[1]-v[0])*np.mean([t/len(g) for t, g in zip(times, groups)])


def audit():
    records = json.loads((DEST/'propulsion.json').read_text())['records']
    pairs = {}
    for rec in records:
        s, k = rec['seed'], rec['sign']
        with np.load(DEST/f'{s}_{k}.npz') as z:
            xy = z['trace'][:, :39].reshape(-1, 13, 3)[:, :, :2]
        values = np.array([rates(xy, rec['rows'], n) for n in range(1, 12)])
        np.testing.assert_allclose(values[5].sum(), rec['delta']['motion'][0], atol=1e-8, rtol=0)
        pairs[s, k] = values
    seeds = np.array([(pairs[s, -1]+pairs[s, 1])/2 for s in range(6)])
    mean = seeds.mean(axis=0)
    wins = [sum(row[i] < min(0, *np.delete(row,i)) for row in seeds[:,5,1:3]) for i in range(2)]
    result = dict(seed=seeds.tolist(), mean=mean.tolist(), direction_wins=list(map(int,wins)))
    (DEST/'trunk_motion.json').write_text(json.dumps(result, indent=2))
    print(seeds[:,5].round(2), mean.round(2), wins)


if __name__ == '__main__':
    audit()
