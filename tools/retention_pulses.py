"""Cross ORN strength and duration at a fixed two-second readout."""
from score_matched_retention import (OUT,ORDERS,ix,np,restore,tempfile,Path,os,
                                    PHASES,NAMES,json,ProcessPoolExecutor,hashlib)


def probe(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    groups=dict(kc=st['kc'],app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    cache={}
    values=np.empty((2,2,2,2,2,2,2,6))
    with tempfile.TemporaryDirectory() as folder:
        for i,j in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[j]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,Path(folder)/'roundtrip.olb')
            with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                assert str(z['graph'])==digest
                np.testing.assert_array_equal(z['naive'],p.km_initial)
                np.testing.assert_array_equal(z['trained'],p.km)
                for u,m in np.ndindex(2,2):
                    name=ORDERS[u]+('_retrained' if m==0 else '_no_sugar')
                    w=z[name]
                    assert w.shape==p.km.shape and np.isfinite(w).all()
                    key=hashlib.sha256(w.tobytes()).digest()
                    if key not in cache:
                        p.km[:]=w
                        network=p.bake(stripped)
                        args=(s,g,'paired',ref['parameters'],groups,network)
                        blank=ix.read_snapshot(*args,indexed=True,blank=True)
                        x=np.empty((2,2,2,6))
                        for a,h,d in np.ndindex(2,2,2):
                            odor='AB'[a]
                            ids=st['odor_'+odor.lower()]
                            sides=tuple(np.sort(ids[labels[ids]%4==j]) for j in (1,2))
                            r=ix.read_snapshot(*args,indexed=True,square=True,odor=odor,receptors=sides,
                                               pulse=(75.*(h+1),1000*(d+1)))
                            x[a,h,d]=[r[n]-blank[n] for n in [*NAMES,'kc']]
                        cache[key]=x
                    values[i,u,j,m]=cache[key]
    with np.load(OUT/f'probe-{s}.npz') as z:
        assert list(z['phases'])==list(PHASES) and list(z['names'])==list(NAMES)
        ref_values=z['values']
        for u,m in np.ndindex(2,2):
            name=ORDERS[u]+('_retrained' if m==0 else '_no_sugar')
            np.testing.assert_array_equal(values[:,u,:,m,:,1,1,:5],ref_values[:,:,PHASES.index(name)])
    print(s,len(cache),flush=True)
    np.savez_compressed(OUT/f'pulse-{s}.npz',panel=values)
    return values


def summarize(panel):
    if panel.shape!=(6,2,2,2,2,2,2,2,6) or not np.isfinite(panel).all():
        raise ValueError('invalid pulse panel')
    gain=panel[:,:,:,:,0]-panel[:,:,:,:,1]
    v=(gain[:,:,:,0]-gain[:,:,:,1]).mean((1,2))
    v[:,1]*=-1
    ok=(v[...,0]>0)&(v[...,2]<0)
    means=v.mean(0)
    joint=ok.all(1).sum(0)
    passed=(joint>=5)&(means[...,0]>0).all(0)&(means[...,2]<0).all(0)
    return dict(mean=means.tolist(),joint=joint.tolist(),per_odor=ok.sum(0).tolist(),
                supported=passed.tolist(),seed=v.tolist(),kc=panel[...,5].mean((0,1,2,3,4)).tolist())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        panel=np.stack(list(pool.map(probe,range(6))))
    result=summarize(panel)
    (OUT/'pulses.json').write_text(json.dumps(result,indent=2))
    print('joint',result['joint'],'per odor',result['per_odor'])
    print(np.round(result['mean'],3))
