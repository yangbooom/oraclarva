"""Attribute matched training updates, then project them onto fixed sensory histories."""
from retention_gate import (OUT, ORDERS, ix, np, restore, tempfile, Path, schedule,
                            ProcessPoolExecutor, brain_sim, patch, json)

DEST=OUT/'threshold6'


def run(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    kernel=brain_sim._run_kernel
    with np.load(DEST/'sensory_raw.npz') as z:
        x=z['counts'][0,s,...,6:]
    n=(x[...,:2,:].mean(-2)-x[...,2,:]).mean((1,3))
    result=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,o in enumerate(ORDERS):
            pair=[]
            for g in ('A+','B+'):
                p,stripped,_=restore(s,o,g,net,ctx,st,Path(tmp)/'graph.olb')
                p.km[:]=p.km_initial
                credit=np.zeros((len(st['dan']),*p.km.shape))
                def observe(*args):
                    return kernel(*args,credit_probe=credit)
                with patch.object(brain_sim,'_run_kernel',observe):
                    for t in range(3):
                        ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                            background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                            **schedule(st,o,g))
                with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                    np.testing.assert_array_equal(p.km,z['trained'])
                np.testing.assert_allclose(credit.sum(0),p.km-p.km_initial,atol=1e-10)
                pair.append(credit)
            v=n[i]@(pair[0]-pair[1])
            result.append((v[...,st['app_local']].mean(-1)-v[...,st['av_local']].mean(-1))*[1,-1])
    return [int(net.skids[k]) for k in st['dan']],result


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(run,range(6)))
    ids=rows[0][0]
    assert all(row[0]==ids for row in rows)
    data=np.array([row[1] for row in rows])
    x=data.mean(1)
    ref=json.loads((DEST/'kc_drive.json').read_text())['8-raw']['weight']['seed']
    np.testing.assert_allclose(x.sum(1),ref,atol=1e-8)
    np.savez_compressed(DEST/'dan_credit.npz',skids=ids,credit=data)
    for a in range(2):
        y=x[:,:,a]
        magnitude=np.abs(y).sum(0)
        for j in np.argsort(-magnitude)[:3]:
            print(a,ids[j],round(magnitude[j]/magnitude.sum(),4),y[:,j].round(2))
