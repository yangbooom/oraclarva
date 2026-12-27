"""Keep all sugar and fictive punishment draw slots fixed across five arms."""
from matched_retention import OUT,ORDERS,ix,np,ProcessPoolExecutor,os,restore,Path,tempfile
from matched_training import NAMES,json

DEST=OUT/'valence10'
ARMS=('omit','sugarA','sugarB','punishA','punishB')


def schedule(st,order,arm):
    if arm not in ARMS or order not in ORDERS:
        raise ValueError('unexpected arm')
    def odor(a):
        return {int(i):150. for i in sorted(st['odor_'+a.lower()])}
    extra=[]
    for a,window in zip(order,((0.,2000.),(7000.,9000.))):
        rates={int(i):150. if arm==kind+a else 0. for kind in ('sugar','punish') for i in sorted(st[kind])}
        if len(rates)!=10:
            raise ValueError('overlapping or missing reinforcers')
        extra.append((rates,window))
    return dict(poisson_inputs=odor(order[0]),stim_window_ms=(0.,2000.),
                extra_inputs=(*extra,(odor(order[1]),(7000.,9000.))))


def run(s,alternate=False):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    groups=dict(app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    with tempfile.TemporaryDirectory() as tmp:
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,Path(tmp)/'ref.olb')
    assert p.da_threshold==8
    w=np.empty((2,5,*p.km.shape))
    y=np.empty((2,5,3,len(NAMES)))
    for i,o in enumerate(ORDERS):
        for j,g in enumerate(ARMS):
            p.km[:]=p.km_initial
            for t in range(3):
                ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,o[::-1] if alternate and t==1 else o,g))
            w[i,j]=p.km
            args=(s,'A+','paired',ref['parameters'],groups,p.bake(stripped))
            for h,a in enumerate('AB-'):
                if a=='-':
                    r=ix.read_snapshot(*args,indexed=True,blank=True)
                else:
                    ids=st['odor_'+a.lower()]
                    sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                    r=ix.read_snapshot(*args,indexed=True,square=True,odor=a,receptors=sides)
                y[i,j,h]=[r[k] for k in NAMES]
    assert np.isfinite(y).all() and np.isfinite(w).all()
    out=DEST/'alternate' if alternate else DEST
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/f'{s}.npz',weights=w,values=y,initial=p.km_initial,arms=ARMS,names=NAMES,
                        orders=[[o,o[::-1] if alternate else o,o] for o in ORDERS])
    print('finished',s,flush=True)
    return y


def score(y):
    if y.shape!=(6,2,5,3,len(NAMES)) or not np.isfinite(y).all():
        raise ValueError('incomplete panel')
    v=(y[:,:,:,:2]-y[:,:,:,2:]).mean(1)
    paired=v[:,1:].reshape(6,2,2,2,len(NAMES))
    d=(paired[:,:,0]-paired[:,:,1])*np.array([[1,-1],[-1,1]])[...,None]
    return d


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        y=np.stack(list(pool.map(run,range(6))))
    d=score(y)
    for i,k in enumerate(NAMES):
        a=d[...,i]
        print(k,a.mean(0), (a>0).all(2).sum(0), (a>0).all((1,2)).sum())
    (DEST/'aligned.json').write_text(json.dumps(d.tolist()))
