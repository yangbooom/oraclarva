"""Measure indirect recall after blocking two modulatory rows during acquisition."""
from dan_controls import IDS, DEST, ORDERS, ix, np, restore, tempfile, Path, schedule, ProcessPoolExecutor
from matched_training import NAMES


def run(s, split=False):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    ids=[int(net.skids[k]) for k in st['dan']]
    groups=dict(app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    def read(network):
        args=(s,'A+','paired',ref['parameters'],groups,network)
        blank=ix.read_snapshot(*args,indexed=True,blank=True)
        values=[]
        for odor in 'AB':
            receptors=st['odor_'+odor.lower()]
            sides=tuple(np.sort(receptors[labels[receptors]%4==b]) for b in (1,2))
            r=ix.read_snapshot(*args,indexed=True,square=True,odor=odor,receptors=sides)
            values.append([r[n]-blank[n] for n in NAMES])
        return np.array(values)
    baseline=read(net)
    delta=np.empty((2,2,len(st['kc']),len(st['mbon'])))
    recall=np.empty((2,2,*baseline.shape))
    if split:
        with np.load(DEST/'dan_residual.npz') as z:
            delta=z['delta'][s]
            np.testing.assert_array_equal(z['ids'],[net.skids[k] for k in st['mbon']])
            mask=np.isin(z['ids'],['15421363','3299214'])
            assert mask.sum()==2
            expected=z['recall'][s]
        with tempfile.TemporaryDirectory() as tmp:
            p,stripped,_=restore(s,ORDERS[0],"A+",net,ctx,st,Path(tmp)/"graph.olb")
        result=np.empty((3,*recall.shape))
        for i,b in np.ndindex(2,2):
            for j,keep in enumerate((mask,~mask,np.ones_like(mask))):
                p.km[:]=p.km_initial+delta[i,b]*keep
                result[j,i,b]=read(p.bake(stripped))-baseline
        np.testing.assert_array_equal(result[2],expected)
        return result[:2]
    with tempfile.TemporaryDirectory() as tmp:
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            p,stripped,_=restore(s,o,g,net,ctx,st,Path(tmp)/'graph.olb')
            p.km[:]=p.km_initial
            if i==b==0:
                np.testing.assert_array_equal(read(p.bake(stripped)),baseline)
            p.modulation[[ids.index(k) for k in IDS]]=0
            for t in range(3):
                ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,o,g))
            delta[i,b]=p.km-p.km_initial
            recall[i,b]=read(p.bake(stripped))-baseline
    return delta,recall,st['app_local'],st['av_local'],[net.skids[k] for k in st['mbon']]


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(run,range(6)))
    delta,recall,app,av,ids=map(np.stack,zip(*rows))
    for key in (app,av,ids):
        assert (key==key[0]).all()
    count=np.count_nonzero(delta,axis=(-1,-2))
    with np.load(DEST/'dan_controls.npz') as z:
        np.testing.assert_array_equal(count,z['changed'][:,2])
    np.savez_compressed(DEST/'dan_residual.npz',delta=delta,recall=recall,app=app[0],av=av[0],ids=ids[0],names=NAMES)
    print(count.ravel(),np.count_nonzero(delta[...,app[0]]),np.count_nonzero(delta[...,av[0]]))
    print(ids[0][np.any(delta,axis=(0,1,2,3))])
    print(NAMES,np.count_nonzero(recall,axis=(0,1,2,3)),np.count_nonzero(recall[:,:,0]-recall[:,:,1],axis=(0,1,2)))
