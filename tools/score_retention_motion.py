"""Compare closed-loop gradient preference with independent donor-path responses."""
from retention_motion import DEST,OUT,np,json,components
from retention_transfer import score as neural_score


def score(x,neural):
    if (x.shape!=(6,2,2,2,2,2,2) or neural.shape!=(6,2,4)
            or not np.isfinite(x).all() or not np.isfinite(neural).all()):
        raise ValueError('incomplete panel')
    gradient=x[...,1,:]-x[...,0,:]
    gain=gradient[...,0,:]-gradient[...,1,:]
    d=gain[...,0,:]-gain[...,1,:]
    d[...,1]*=-1
    v=d.mean((1,2))
    pos=v>0
    both=int(pos.all(1).sum())
    aligned=pos & (neural[...,0]>0) & (neural[...,1]<0)
    return dict(mean=v.mean(0).tolist(),seed=v.tolist(),positive=pos.sum(0).tolist(),
                both=both,supported=bool(both>=5 and (v.mean(0)>0).all()),
                neural_motion=aligned.sum(0).tolist(),joint=int(aligned.all(1).sum()),
                by_initial_order=d.mean((0,2)).tolist(),by_omission_order=d.mean((0,1)).tolist())


def stages(initial,control,terminal):
    if initial.shape!=(6,2) or not np.isfinite(initial).all():
        raise ValueError('invalid initial preference')
    def preference(x):
        if x.shape!=(6,2,2,2,2,2,2) or not np.isfinite(x).all():
            raise ValueError('invalid stage panel')
        g=x[...,1,:]-x[...,0,:]
        return ((g[:,:,:,0]-g[:,:,:,1])*[1,-1]).mean((1,2))
    ext,rest=preference(control).transpose(1,0,2)
    retrained,omitted=preference(terminal).transpose(1,0,2)
    shrink=np.abs(initial)-np.abs(ext)
    gain=retrained-ext
    e=(shrink>0).sum(0)
    r=((gain>0)&(retrained>0)).sum(0)
    passed=(((initial>0).sum(0)>=5)&(initial.mean(0)>0)&(e>=5)&(shrink.mean(0)>0)
            &(r>=5)&(gain.mean(0)>0)&(retrained.mean(0)>0))
    values=dict(initial=initial,unrewarded=ext,rest_retrained=rest,retrained=retrained,
                no_sugar=omitted,shrink=shrink,gain=gain)
    return dict(seed={k:v.tolist() for k,v in values.items()},
                mean={k:v.mean(0).tolist() for k,v in values.items()},
                extinction=e.tolist(),reacquisition=r.tolist(),supported=passed.tolist())


def main():
    with np.load(OUT/'transfer.npz') as z:
        neural=np.array(neural_score(z['panel'])['seed'])
    files=json.loads((DEST/'files.json').read_text())
    with np.load(DEST/'panel.npz') as z:
        x=z['center']
    cache={}
    parts={k:np.full_like(x,np.nan) for k in ('center','forward','backward','lateral')}
    for key in np.ndindex(x.shape):
        s,i,u,b,m,j,a=key
        name=files[','.join(map(str,key))]
        if name not in cache:
            with np.load(DEST/name) as z:
                assert name==f"{s}-{a}-{str(z['graph'])}-{2*j-1}.npz"
                assert z['gy']==5000*(2*j-1)
                cache[name]=components(z['trace'])
        for k,val in parts.items():
            val[key]=cache[name][k]
    np.testing.assert_array_equal(parts['center'],x)
    result={k:score(val,neural) for k,val in parts.items()}
    np.testing.assert_allclose(sum(np.asarray(result[k]['seed']) for k in ('forward','backward','lateral')),
                               result['center']['seed'],atol=1e-8,rtol=0)
    if (DEST/'stages-panel.npz').exists():
        from matched_a import DEST as initial_dir
        baseline=json.loads((initial_dir/'report.json').read_text())['center']
        initial=np.array([baseline[k]['seed'] for k in ('M4','reciprocal_B')]).T
        with np.load(DEST/'stages-panel.npz') as z:
            result['stages']=stages(initial,z['center'],x)
        print(result['stages']['mean'])
    (DEST/'score.json').write_text(json.dumps(result,indent=2))
    print(result['center'])


if __name__=='__main__':
    main()
