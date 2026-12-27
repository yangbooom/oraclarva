"""Compare archived uniform activity over identical durations and cast-locked windows."""
import json
import numpy as np
from scipy.signal import lfilter
from audit_first_heading import ROOT


def rolling(x):
    c=np.vstack((np.zeros((1,x.shape[1]),dtype=np.int64),np.cumsum(x,axis=0)))
    return c[500:]-c[:-500]


def read(s,l,g):
    tag=f'{s}-{l}-{g}'
    with np.load(ROOT/f'naive_ms98/{tag}-A-0.npz') as z:
        raw=z['counts'].astype(np.int64)
        assert z['names'].tolist()==['app','av','forward','MDN','left','right','PDM-DN']
        sizes=z['sizes']
    with np.load(ROOT/f'hjk_replay98/{tag}-0.npz') as z:
        y=z['original']
        np.testing.assert_array_equal(y[1:,:5],raw[:-1,[4,5,3,2,6]])
        np.testing.assert_array_equal(z['mbon'][:,0],raw[:,:2])
    t=np.flatnonzero(y[:,5:].any(1))
    n=int(t[0]) if len(t) else None
    assert n is None or n>1000
    delivered=np.vstack((np.zeros((1,7),dtype=np.int64),raw[:-1]))
    roll=rolling(delivered)
    gate=lfilter([1],[1,-np.exp(-.002)],delivered[:,-1])
    peak=int(np.argmax(gate))
    return dict(peak_gate_tick=peak,peak_gate=float(gate[peak]),gate_10240=float(gate[10240]),
                gate_at_cast=None if n is None else float(gate[n]),
                seed=s,slot=l,group=g,cast=n,
                initial=(raw[:1000].sum(0)/sizes).tolist(),full=(raw.sum(0)/sizes/20).tolist(),
                max500=roll.max(0).tolist(),peak=int(np.argmax(roll[:,-1]))+499),roll


def main():
    d={(s,l,g):read(s,l,g) for s in range(6) for l in (1,2) for g in ('A+','B+')}
    rows=[]
    for (s,l,g),(row,roll) in d.items():
        t=row['cast']
        if s!=5:
            assert t is not None
            row['matched']=[a[t-500].tolist() for a in (roll,d[5,l,g][1])]
        else:
            assert t is None
        rows.append(row)
    for key in ('initial','full','max500'):
        print(key,np.round(np.array([r[key] for r in rows]).reshape(6,4,7).mean(1),3))
    pairs=np.array([r['matched'] for r in rows[:20]])
    print('means',pairs.mean(0),'higher',np.sum(pairs[:,0]>pairs[:,1],axis=0))
    print('PDM',pairs[:,:,-1].tolist())
    print('PDM peaks',[(r['seed'],r['max500'][-1],r['peak']) for r in rows])
    print('gates',[(r['seed'],r['peak_gate_tick'],round(r['peak_gate'],2),
                    round(r['gate_at_cast'] or 0,2),round(r['gate_10240'],2)) for r in rows])
    (ROOT/'seed5_activity98.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
