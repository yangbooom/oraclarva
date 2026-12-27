"""Evaluate frozen KC to MBON changes against a common naive presynaptic train."""
from concurrent.futures import ProcessPoolExecutor
from sugar_cross import OUT,GAP,ix,np,json,ORDERS,graph_for,os
from verify_matched_movement import stats


def project(counts,diff,app,av):
    if counts.ndim!=1 or diff.ndim!=2 or diff.shape[0]!=len(counts):
        raise ValueError('invalid KC layout')
    v=counts@diff
    pos,neg=float(v[app].mean()),float(v[av].mean())
    return [pos,neg,pos-neg]


def run(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    kc,mb=st['kc'],st['mbon']
    net=ctx.network(s)
    initial=net.weights[kc][:,mb].toarray()
    groups=dict(kc=kc,app=mb[st['app_local']],av=mb[st['av_local']])
    def read(odor,mode):
        ids=st['odor_'+odor.lower()]
        sides=tuple(np.sort(ids[labels[ids]%4==side]) for side in (1,2))
        counts=np.zeros(len(kc),dtype=np.int64)
        r=ix.read_snapshot(s,'A+','learning_off',ref['parameters'],groups,net,
                           receptors=sides,odor=odor,indexed=True,blank=mode=='blank',
                           square=mode=='square',kc_counts=counts)
        np.testing.assert_allclose(counts.mean()/2,r['kc'],rtol=0,atol=1e-12)
        return counts
    blank=read('A','blank')
    np.testing.assert_array_equal(blank,read('B','blank'))
    spikes=np.array([[read(o,m) for o in 'AB'] for m in ('triangle','square')])
    def matrix(path):
        trained=ix.restore(path,net,s)
        w=trained.weights[kc][:,mb].toarray()
        assert (trained.weights!=net.weights).nnz==np.count_nonzero(w!=initial)
        return w
    panel=np.empty((2,2,2,2,2,3))
    for j,o in enumerate(ORDERS):
        for e in range(2):
            gap=matrix(GAP/f'{s}-{o}-{o[e]}+.olb')
            for arm,g in enumerate(('A+','B+')):
                path=graph_for(s,o,g) if o[e]==g[0] else OUT/f'{s}-{o}-{g}.olb'
                diff=matrix(path)-gap
                for m in range(2):
                    for odor in range(2):
                        panel[m,j,e,arm,odor]=project(spikes[m,odor]-blank,diff,st['app_local'],st['av_local'])
    np.savez_compressed(OUT/f'kc{s}.npz',panel=panel,blank=blank,spikes=spikes,kc=kc,mb=mb)
    return panel


def score(x):
    if x.shape!=(6,2,2,2,2,2,3) or not np.isfinite(x).all():
        raise ValueError('incomplete KC panel')
    out={}
    for m,name in enumerate(('triangle','square')):
        d=x[:,m,...,2]
        a=d[:,:,:,0,0]-d[:,:,:,0,1]
        b=d[:,:,:,1,1]-d[:,:,:,1,0]
        joint=int(((a.mean((1,2))>0)&(b.mean((1,2))>0)).sum())
        out[name]=dict(A=stats(a.mean(2)),B=stats(b.mean(2)),joint=joint,
                       supported=bool(joint>=5 and a.mean()>0 and b.mean()>0))
        print(name,joint,a.mean(),b.mean(),flush=True)
    return out


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        x=np.array(list(pool.map(run,range(6))))
    (OUT/'kc.json').write_text(json.dumps(score(x),indent=2))
