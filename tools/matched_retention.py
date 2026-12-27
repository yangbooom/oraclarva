"""Resume archived matched reward training using the original plastic projection."""
from matched_odor_cross import DEST,ORDERS,graph_for,ix,np,Path,tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
import sys

OUT=DEST.parent/'matched_retention98'


def restore(s,o,g,net,ctx,st,tmp):
    d=ix.base.d
    path=graph_for(s,o,g)
    trained=ix.restore(path,net,s)
    kc,mb,dan=(st[k] for k in ('kc','mbon','dan'))
    links=net.contacts[dan][:,mb].toarray()
    p=d.Plasticity(kc,mb,dan,links/np.maximum(links.sum(axis=1,keepdims=True),1.),
                   eta=d.ETA,da_threshold=d.THRESHOLD,learn=True)
    stripped=p.attach(net)
    p.km[:]=trained.weights[kc][:,mb].toarray()
    baked=p.bake(stripped)
    assert (baked.weights!=trained.weights).nnz==0
    ix.base.export_graph(tmp,baked,ctx.background_hz,ctx.background_mv,s)
    if tmp.read_bytes()!=path.read_bytes():
        raise ValueError('restored network differs from original')
    return p,stripped,ix.base.digest(path)


def schedule(st,order,reward=None,rest=False):
    if order not in ORDERS or reward not in (None,'A+','B+') or (rest and reward):
        raise ValueError('invalid exposure')
    def rates(a):
        return {int(i):0. if rest else 150. for i in sorted(st['odor_'+a.lower()])}
    sugar=ix.base.d.paired_sugar_windows(st['sugar'],reward==order[1]+'+',omit=reward is None)
    return dict(poisson_inputs=rates(order[0]),stim_window_ms=(0.,2000.),
                extra_inputs=(*sugar,(rates(order[1]),(7000.,9000.))))


def resume(s,check_only=False):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    with tempfile.TemporaryDirectory() as folder:
        for o,g in product(ORDERS,('A+','B+')):
            p,stripped,digest=restore(s,o,g,net,ctx,st,Path(folder)/'check.olb')
            if check_only:
                continue
            def exposure(trial,ms,**inputs):
                ix.base.d.cond.simulate(stripped,ms,seed=s*100+trial,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,**inputs)
            states=dict(naive=p.km_initial.copy(),trained=p.km.copy())
            exposure(30,20000.)
            states['retained']=p.km.copy()
            for arm in (*ORDERS,'rest'):
                p.km[:]=states['retained']
                for i in range(3):
                    exposure(31+i,10000.,**schedule(st,o if arm=='rest' else arm,rest=arm=='rest'))
                states[arm]=p.km.copy()
                for suffix,reward in (('_retrained',g),('_no_sugar',None)):
                    p.km[:]=states[arm]
                    for i in range(3):
                        exposure(34+i,10000.,**schedule(st,o,reward))
                    states[arm+suffix]=p.km.copy()
            name=OUT/f'{s}-{o}-{g}.npz'
            tmp=name.with_suffix('.partial.npz')
            np.savez_compressed(tmp,graph=digest,**states)
            tmp.replace(name)
    print('verified' if check_only else 'saved',s,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    if '--check' in sys.argv:
        for s in range(6):
            resume(s,True)
    else:
        OUT.mkdir(exist_ok=True)
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(resume,range(6)))
