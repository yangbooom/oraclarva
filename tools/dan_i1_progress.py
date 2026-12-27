"""Audit only fully recorded arms, without making the final timing decision."""
from check_dan_i1 import DEST,ARMS,specific_loss,schedule,json,np


def summarize(w,cols):
    a=np.abs(w[:,:,cols])
    if len(a)!=4 or not np.isfinite(a).all() or (np.diff(a,axis=0)>0).any():
        raise ValueError('expected three nonincreasing weight updates')
    f=np.array(specific_loss(w,cols))
    d=a[:-1]-a[1:]
    return dict(loss=f[1:].tolist(),increment=np.diff(f).tolist(),
                changed=(d>0).sum(axis=(1,2)).tolist(),
                extinguished=((a[0]>0)&(a[-1]==0)).sum().item())


def ceiling(forward,backward):
    # F > U > B implies F > B for the same unpaired control within each seed.
    diff=np.asarray(forward)-np.asarray(backward)
    if diff.shape!=(6,) or not np.isfinite(diff).all():
        raise ValueError('six complete pairs required')
    return dict(max_possible=int((diff>0).sum()),gap=diff.tolist(),mean=float(diff.mean()))


def audit(arm,cols):
    rows=[]
    for s in range(6):
        report=json.loads((DEST/f'{s}_{arm}.json').read_text())
        assert (report['seed'],report['arm'])==(s,arm)
        r=report['records']
        assert [(v['cycle'],v['start'],v['end']) for v in r]==[
            (i,a,b) for i in range(3) for a,b,*_ in schedule(arm)]
        original=json.loads((DEST/f'{s}_forward.json').read_text())
        assert [v['bg'] for v in r]==[v['bg'] for v in original['records']]
        with np.load(DEST/f'{s}_{arm}.npz') as z:
            w,t=z['weights'],z['targets']
        with np.load(DEST.parent/f'crossed_weights98/seed{s}.npz') as z:
            np.testing.assert_array_equal(w[0],z['initial'])
        assert set(cols)<=set(t) and len(t)==9
        for i in range(3):
            drop=abs(w[i][:,t]).sum()-abs(w[i+1][:,t]).sum()
            np.testing.assert_allclose(drop,sum(v['loss'] for v in r if v['cycle']==i),atol=1e-8)
        during=[v for v in r if 240<=v['start']<270]
        post=[v for v in r if 270<=v['start']<272]
        rows.append(dict(seed=s,**summarize(w,cols),readout=report['readout'],
                         above=np.sum([v['above'] for v in during],axis=0).tolist(),
                         post=np.sum([v['above'] for v in post],axis=0).tolist(),
                         spikes=np.sum([v['spikes'] for v in during],axis=0).tolist()))
    return rows


if __name__=='__main__':
    m=json.loads((DEST.parent/'crossed_weights98/manifest.json').read_text())
    cols=m['columns']['i']
    assert [m['mbon'][j] for j in cols]==['7802210','16797672']
    out={}
    for arm in ARMS:
        if not all((DEST/f'{s}_{arm}.json').is_file() for s in range(6)):
            continue
        rows=audit(arm,cols)
        out[arm]=rows
        print(arm)
        for key in ('loss','changed','extinguished','above','post','spikes'):
            x=np.array([r[key] for r in rows])
            print(key,x.mean(0).round(5),x.min(),x.max())
    if not out:
        raise RuntimeError('no complete arm')
    if 'forward' in out and 'backward' in out:
        out['bound']=ceiling(*[[r['readout']['B'] for r in out[arm]]
                              for arm in ('forward','backward')])
        print(out['bound'])
    (DEST/'progress.json').write_text(json.dumps(out,indent=2))
