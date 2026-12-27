"""Validate continuous timing records and test the predeclared reversal."""
from dan_i1_timing import ARMS,DEST,np,json,schedule


def reversal(forward,backward):
    x,y=np.asarray(forward),np.asarray(backward)
    if x.shape!=(6,) or y.shape!=(6,) or not np.isfinite([x,y]).all():
        raise ValueError('six paired seeds required')
    n=int(((x>0)&(y<0)).sum())
    return dict(n=n,forward=x.tolist(),backward=y.tolist(),
                supported=bool(n>=5 and x.mean()>0 and y.mean()<0))


def specific_loss(w,cols):
    magnitude=np.abs(w[:,:,cols]).sum(axis=(1,2))
    if magnitude[0]<=0 or not np.isfinite(magnitude).all():
        raise ValueError('invalid initial weight mass')
    return (1-magnitude/magnitude[0]).tolist()


def contrasts(signals):
    out={}
    for arm,base in [('forward','off'),('forward','no_dan'),('forward','unpaired'),
                     ('backward','unpaired'),('adjacent','unpaired')]:
        x=np.array([[signals[s,arm][o]-signals[s,base][o] for o in 'AB'] for s in range(6)])
        out[arm+'-'+base]=dict(A=x[:,0].tolist(),B=x[:,1].tolist(),
                              B_minus_A=(x[:,1]-x[:,0]).tolist())
    return out


def verify():
    manifest=json.loads((DEST.parent/'crossed_weights98/manifest.json').read_text())
    cols=manifest['columns']['i']
    assert [manifest['mbon'][j] for j in cols]==['7802210','16797672']
    signals={}
    details=[]
    for s in range(6):
        for arm in ARMS:
            row=json.loads((DEST/f'{s}_{arm}.json').read_text())
            assert (row['seed'],row['arm'])==(s,arm)
            records=row['records']
            intervals=[(i,a,b) for i in range(3) for a,b,*_ in schedule(arm)]
            assert [(v['cycle'],v['start'],v['end']) for v in records]==intervals
            with np.load(DEST/f'{s}_{arm}.npz') as z:
                w,t=z['weights'],z['targets']
            assert len(w)==4 and len(t)>0 and np.isfinite(w).all()
            assert (np.diff(abs(w),axis=0)<=0).all()
            bg=[r['bg'] for r in records]
            if arm=='forward':
                initial,targets,reference=w[0],t,bg
            assert bg==reference
            np.testing.assert_array_equal(t,targets)
            np.testing.assert_array_equal(w[0],initial)
            if arm=='off':
                np.testing.assert_array_equal(w[0],w[-1])
            loss=abs(w[0][:,t]).sum()-abs(w[-1][:,t]).sum()
            np.testing.assert_allclose(loss,sum(v['loss'] for v in records),atol=1e-8)
            during=[v for v in records if 240<=v['start']<270]
            assert sum(v['end']-v['start'] for v in during)==90
            assert all(v['step_ms']==10 for v in during)
            post=[v for v in records if 270<=v['start']<272]
            assert len(post)==6 and all(v['step_ms']==10 for v in post)
            assert set(cols)<=set(t)
            details.append(dict(seed=s,arm=arm,loss=float(loss),
                i1_fraction=specific_loss(w,cols),
                post_above=np.sum([v['above'] for v in post],axis=0).tolist(),
                post_peak=np.max([v['peak_sampled'] for v in post],axis=0).tolist(),
                spikes=np.sum([v['spikes'] for v in during],axis=0).tolist(),
                above=np.sum([v['above'] for v in during],axis=0).tolist()))
            signals[s,arm]=row['readout']
    result={}
    for odor in 'BA':
        def change(arm):
            return [signals[s,arm][odor]-signals[s,'unpaired'][odor] for s in range(6)]
        result[odor]=reversal(change('forward'),change('backward'))
        for arm in ('adjacent','off','no_dan'):
            result[odor][arm]=change(arm)
    print(result)
    (DEST/'verified.json').write_text(json.dumps(dict(signals=result,details=details,contrasts=contrasts(signals)),indent=2))


if __name__=='__main__':
    verify()
