"""Static event-aligned check of the stored 1 ms delayed A6 muscle channels."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1/bilateral_recovery98'


def events(x):
    spikes = np.flatnonzero(x[:,44])
    counts = Counter(total=len(spikes))
    for i,(a,b) in enumerate(zip(spikes,spikes[1:])):
        t,j = np.nonzero(x[a+1:b,39:44])
        kind = 'only' if not len(j) else ('wave' if list(j)==[4,3,2,1,0] and np.all(np.diff(t)>0) else 'other')
        counts[kind]+=1
        if x[[a,b],39:44].any():
            counts['simultaneous']+=1
            continue
        if kind=='other':
            continue
        for pos in ([i,i+1] if kind=='only' else [i]):
            label = kind if pos==i else 'end'
            tick = spikes[pos]
            if tick<100 or tick+468>len(x) or (pos and tick-spikes[pos-1]<100) or (pos+1<len(spikes) and spikes[pos+1]-tick<100):
                counts['omitted_'+label]+=1
                continue
            def delta(t):
                return x[t:t+100,56:58].max(0)-x[t-100:t,56:58].max(0)
            yield label,np.r_[delta(tick+368),delta(tick)]
    yield 'counts',counts


def stats(v):
    a=np.asarray(v)
    return [(int(np.all(z>0,axis=1).sum()),len(a),round(float(np.median(z.mean(1))),6)) for z in np.hsplit(a,2)]


if __name__=='__main__':
    total=Counter()
    data=defaultdict(list)
    for seed in range(6):
        for sign in (-1,1):
            with np.load(ROOT/f'{seed}_{sign}.npz') as z:
                x=z['trace']
            if x.shape!=(120000,58) or not np.isfinite(x).all() or not np.isin(x[:,39:45],[0,1]).all():
                raise ValueError('invalid trace')
            trial=defaultdict(list)
            for key,v in events(x):
                if key=='counts':
                    total.update(v)
                else:
                    trial[key].append(v)
                    data[key].append(v)
            print(seed,sign,{k:stats(v)[0] for k,v in trial.items()})
    print(total,{k:stats(v) for k,v in data.items()})
