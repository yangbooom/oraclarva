"""Verify saved uniform lesion recordings and score physical displacement."""
import json
import numpy as np
from recovery_lesion import output_dir,DEST,measure,trains,first


def motion(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]
    axis=p[:-1,6]-p[:-1,12]
    length=np.linalg.norm(axis,axis=1)
    if (length<=0).any():
        raise ValueError('undefined posterior direction')
    delta=np.diff(p[:,4:11].mean(1),axis=0)
    return float(1e6*((axis*delta).sum(1)/length).sum())


def check(descending=False):
    out=output_dir(descending)
    rows=json.loads((out/'report.json').read_text())
    assert [r['seed'] for r in rows]==list(range(6))
    for r in rows:
        s=r['seed']
        with np.load(DEST/f'{s}_11.npz') as a,np.load(out/f'{s}.npz') as b:
            ref,x=a['x'],b['trace']
        assert x.shape==(40000,55) and np.isfinite(x).all()
        np.testing.assert_array_equal(ref[:,45:],x[:,45:54])
        events=np.flatnonzero(x[:,54])
        assert events.tolist()==r['recovery'] and (np.diff(events)>=4395).all()
        t=min(len(x),int(events[0])+600) if len(events) else len(x)
        if descending:
            inputs=np.flatnonzero(ref[:,49])
            t=int(inputs[0]) if inputs.size else len(ref)
        if descending=="both":
            with np.load(output_dir(True)/f'{s}.npz') as single:
                intact=single['trace']
            arrival=np.flatnonzero(intact[:,54])+600
            stop=int(arrival[0]) if arrival.size else len(x)
            np.testing.assert_array_equal(intact[:stop],x[:stop])
            r['first_recovery_effect']=first(intact[:,44]!=x[:,44])
        if descending is True:
            arrivals=events+600
            r['arrival_lags_ms']=[int(t-arrivals[arrivals<=t][-1])
                if np.any(arrivals<=t) else None for t in np.flatnonzero(x[:,44])]
        assert t==r['first_arrival']
        np.testing.assert_array_equal(ref[:t],x[:t,:54])
        assert first(x[:,44]!=ref[:,44])==r['a6_change']
        for arm,y in [('original',ref),('cut',x)]:
            stats=measure(y)
            assert all(r[arm][k]==v for k,v in stats.items())
            assert int(y[:,44].sum())==r[arm]['a6']
            assert np.flatnonzero(y[:,43]).tolist()==r[arm]['a5_ticks']
            assert len(trains(y))==r[arm]['complete']
            r[arm]['trunk_um']=motion(y)
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--descending',action='store_true')
    parser.add_argument('--both',action='store_const',dest='descending',const='both')
    descending=parser.parse_args().descending
    out=output_dir(descending)
    rows=check(descending)
    for k in ('complete','cycles','a5','a6','excess','trunk_um'):
        a=np.array([[r[m][k] for m in ('original','cut')] for r in rows])
        print(k,a.sum(0).round(2),np.round(a[:,1]-a[:,0],2))
    (out/'verified.json').write_text(json.dumps(rows,indent=2))
