"""Descriptive wave audit of every stored matched learning trial, no trial exclusion."""
from matched_a import SOURCE,DEST,ORDERS,ARMS,np
from shift_two_order import order
from collections import Counter


def audit(x):
    assert x.shape==(20000,46) and np.isfinite(x).all()
    spikes={i:np.flatnonzero(x[:,38+i]) for i in range(1,6)}
    waves=order(spikes)
    counts=Counter(w['order'] for w in waves)
    return counts,tuple((w['a'],w['b'],w['order']) for w in waves)


if __name__=='__main__':
    for odor,folder in zip('AB',(DEST,SOURCE)):
        groups=Counter()
        for s in range(6):
            per_seed=Counter()
            for o in ORDERS:
                for k in (-1,1):
                    events=[]
                    for arm in ARMS:
                        with np.load(folder/f'{s}-{o}-{arm}-{k}.npz') as z:
                            counts,times=audit(z['trace'])
                        per_seed.update(counts)
                        groups["missing_trials"]+=not times
                        events.append(times)
                    groups['triplets']+=1
                    groups['same_timing_and_order']+=len(set(events))==1 and bool(events[0])
                    groups['all_observed_normal']+=all(e and all(t[2]=='4321' for t in e) for e in events)
                    groups['any_missing']+=any(not e for e in events)
                    groups['any_abnormal']+=any(t[2]!='4321' for e in events for t in e)
            print(odor,s,per_seed)
        print(odor,groups)
