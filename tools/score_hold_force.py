"""Paired segment-level time integrals, with 1 ms endpoint samples."""
from hold_force import OUT,TARGET,unique,np,json,ix


def measures(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=37 or not len(a):
        raise ValueError('expected two matched force records')
    if not all(np.isfinite(x).all() and (x>=0).all() for x in (a,b)):
        raise ValueError('bad force record')
    result={}
    for j,(name,scale) in enumerate([('current_pAs',1e9),('motor_events',1),('force_nNs',.001)]):
        delta=(a[:,8*j:8*j+8]-b[:,8*j:8*j+8]).reshape(-1,4,2)
        asym=delta[:,:,0]-delta[:,:,1]
        result[name]=(abs(asym).sum(0)*scale).tolist()
        result[name+'_first']=[int(t[0]) if len(t) else None for t in
                               (np.flatnonzero(v) for v in asym.T)]
    f=np.array(result['force_nNs'])
    result['local']=bool(f[0]>0 and (f[1:]<.5*f[0]).all())
    for name,x in [('base',a),('cut',b)]:
        normal=x[:,24+6:24+11]
        result[name+'_gate']=(normal>=1000).mean(0).tolist()
        result[name+'_normal_nN']=normal.mean(0).tolist()
    return result


def score(key):
    tag='-'.join(map(str,key))
    params=(ix.base.ROOT/f'data/local/research98/seed{key[0]}/body.params').read_text().split()
    assert float(params[10])==1000
    with np.load(OUT/f'{tag}_00.npz') as z:
        x=z['trace']
    t=int(np.flatnonzero(x[:,45])[0])
    start=int(np.flatnonzero(x[t:,39])[0])+t
    assert start+10000<=len(x)
    with np.load(TARGET/f'{tag}_0.npz') as orig,np.load(TARGET/f'{tag}_1.npz') as cut:
        a,b=orig['probe'],cut['probe']
    np.testing.assert_array_equal(a[:t+1],b[:t+1])
    return dict(start=start,early=measures(a[start:start+2500],b[start:start+2500]),
                total=measures(a[start:start+10000],b[start:start+10000]))


if __name__=='__main__':
    rows={'-'.join(map(str,k)):score(k) for k in unique()}
    for window in ('early','total'):
        vals=[r[window] for r in rows.values()]
        print(window, sum(r['local'] for r in vals))
        for k in vals[0]:
            if k=='local': continue
            v=np.array([r[k] for r in vals],float)
            print(k,np.round(np.min(v,0),3),np.round(np.max(v,0),3))
    (TARGET/'report.json').write_text(json.dumps(rows,indent=2))
