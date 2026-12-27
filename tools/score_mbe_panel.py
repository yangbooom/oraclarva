"""Seed-level paired cast contrasts, retaining silence and bilateral events."""
from mbe_restore import OUT, ORDERS, np, json
from score_mbe_restore import summarize
from collections import Counter

ROOT=OUT/'panel'


def measure(x):
    if x.shape!=(20000,2,9) or not np.isin(x[:,:,5:7],[0,1]).all():
        raise ValueError('invalid replay')
    c=x[:,:,5:7]
    t=np.flatnonzero((c[:,0]!=c[:,1]).any(1))
    d=(x[:,0]-x[:,1]).sum(0)
    return (int(t[0]) if t.size else None),np.array([d[5]-d[6],d[0]-d[1],d[4],d[7]+d[8]])


def classify(blank,trial):
    if blank==trial:
        return 'both_equal' if blank is None else 'same_time'
    if blank is None:
        return 'induced'
    return 'suppressed' if trial is None else 'shifted'


def main():
    rows=json.loads((ROOT/'report.json').read_text())
    assert len(rows)==216
    def load(key):
        with np.load(ROOT/f'{key}.npz') as z:
            t,d=measure(z['events'])
            assert rows[key]['cast']==t
            if key.startswith('4-'):
                with np.load(OUT/'replay'/f'{key[2:]}.npz') as old:
                    for name in ('events','concentration'):
                        np.testing.assert_array_equal(z[name],old[name])
            return t,d
    x=np.zeros((6,2,2,2,2,4))
    counts=[Counter() for _ in range(6)]
    for s,j,e in np.ndindex(6,2,2):
        tag=f'{s}-{ORDERS[j]}-{e}'
        t0,d0=load(tag+'-blank-0-0')
        for i,odor in enumerate('AB'):
            for k in (-1,1):
                for source in (0,1):
                    t,d=load(f'{tag}-{odor}-{k}-{source}')
                    counts[s][classify(t0,t)]+=1
                    x[s,i,j,e,source]+=k*(d-d0)
    result=dict(timing=counts)
    for n,name in enumerate(('cast','steer','PDM','j1')):
        result[name]=summarize(x[...,n].mean(4))
    print(result)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
