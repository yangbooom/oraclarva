"""Separate sampled synaptic signs from acquisition event randomness."""
from balanced_valence import (DEST,ORDERS,ARMS,ix,np,os,restore,Path,tempfile,
                              schedule,ProcessPoolExecutor)
from score_balanced_cross import effects

OUT=DEST/'acquisition'


def run(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    with tempfile.TemporaryDirectory() as tmp:
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,Path(tmp)/'check.olb')
    with np.load(DEST/f'{s}.npz') as z:
        target=z['weights'][:,1:3]
        np.testing.assert_array_equal(z['initial'],p.km_initial)
    weights=np.empty((6,*target.shape))
    for r,i,b in np.ndindex(6,2,2):
        p.km[:]=p.km_initial
        for t in range(3):
            ix.base.d.cond.simulate(stripped,10000.,seed=r*100+t,plasticity=p,
                background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                **schedule(st,ORDERS[i],ARMS[b+1]))
        weights[r,i,b]=p.km
        if r==s: np.testing.assert_array_equal(p.km,target[i,b])
    np.savez_compressed(OUT/f'{s}.npz',weights=weights,app=st['app_local'],av=st['av_local'])
    print('trained',s,flush=True)


def report():
    data=[]
    for s in range(6):
        with np.load(OUT/f'{s}.npz') as z:
            data.append(z['weights'])
            app,av=z['app'],z['av']
    w=np.stack(data)
    d=np.moveaxis(w[:,:,:,0]-w[:,:,:,1],(0,1),(-2,-1))
    v=effects(d).sum(1)
    other=np.setdiff1d(np.arange(48),np.r_[app,av])
    for name,ids in [('app',app),('av',av),('other',other)]:
        y=v[:,ids].sum(1)
        print(name,y.round(3),(y/y.sum(1,keepdims=True)).round(3))
    np.save(OUT/'effects.npy',v)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,range(6)))
    report()
