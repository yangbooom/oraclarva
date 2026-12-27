"""Verify causal prefix and audit complete premotor waves, separately from motion."""
import json
import numpy as np
from touch_reignition import DEST
from touch_sham import ROOT, measure
from run_brain_touch_mujoco import recovery_waves


def backward(events, start=12000):
    trains = [np.flatnonzero(events[:,i]) for i in range(25,31)]
    starts = trains[0][trains[0]>=start].tolist()
    waves = []
    for a,b in zip(starts,starts[1:]+[len(events)]):
        middle = [v[(a<v)&(v<b)] for v in trains[1:]]
        if all(len(m)==1 for m in middle):
            wave = [a]+[int(m[0]) for m in middle]
            if min(np.diff(wave))>0:
                waves.append(wave)
    return waves


def features(trace,events):
    def times(i):
        return np.flatnonzero(events[:,i]).tolist()
    row = measure(trace)
    endings = [x for x in times(30) if x>=12000]
    forward = recovery_waves(row['forward_times_s'],endings[-1]*.001 if endings else 12.,40.)
    return dict(mdn=times(2),pair1=times(3),recovery=times(11),waves=backward(events),
                endings=endings,first_forward=next(iter(forward),None),
                backup=row['backup_um'],resume=row['resume_um'])


def load(s,mode):
    with np.load(DEST/f'{s}_{mode}.npz') as z:
        return z['trace'],z['events']


def compare(s,ref):
    x,a = load(s,'original')
    y,b = load(s,'cut')
    full,cut = features(x,a),features(y,b)
    stop = min([40000]+[t+2000 for t in full['recovery']])
    np.testing.assert_array_equal(x[:stop],y[:stop])
    np.testing.assert_array_equal(a[:stop],b[:stop])
    np.testing.assert_allclose([full['backup'],full['resume']],
                               [ref['backup_um'],ref['resume_um']],rtol=0,atol=1e-8)
    def first(z,w):
        v = np.flatnonzero((z!=w).any(axis=1))
        return int(v[0]) if len(v) else None
    return dict(seed=s,original=full,cut=cut,checked=stop,
                first_event=first(a,b),first_output=first(x,y))


if __name__=='__main__':
    refs = [json.loads(v) for v in (ROOT/'data/local/research98/touch98.jsonl').read_text().splitlines()]
    assert sorted(r['seed'] for r in refs)==list(range(6))
    rows = [compare(r['seed'],r) for r in refs]
    pairs = [(r['original']['waves'],r['cut']['waves']) for r in rows]
    preserved = all(a and b and a[0]==b[0] for a,b in pairs)
    eligible = [(a,b) for a,b in pairs if len(a)>1]
    reduced = sum(len(b)<len(a) for a,b in eligible)
    verdict = dict(preserved=preserved,eligible=len(eligible),reduced=reduced,
                   support=preserved and reduced>len(eligible)/2 if eligible else None)
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,**verdict),indent=2))
    print(verdict)
    for r in rows:
        print(r['seed'],r['checked'],r['first_event'],r['first_output'])
        for label in ('original','cut'):
            d=r[label]
            print(label,len(d['waves']),d['mdn'],d['endings'],d['first_forward'],round(d['backup'],2),round(d['resume'],2))
