"""Record 50 ms KC bins without changing ten-slot acquisition."""
from balanced_valence import (ix,np,restore,ORDERS,ARMS,schedule,Path,tempfile,DEST,
                              ProcessPoolExecutor,os)
from matched_delay import patch,sim


def train(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    with tempfile.TemporaryDirectory() as tmp:
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,Path(tmp)/'check.olb')
    with np.load(DEST/f'{s}.npz') as z:
        weights=z['weights']
    kernel=sim._run_kernel
    bins=np.zeros((2,2,3,200,222),np.int32)
    for i,b in np.ndindex(2,2):
        p.km[:]=p.km_initial
        for t in range(3):
            def observe(*args):
                return kernel(*args,kc_bins=bins[i,b,t])
            with patch.object(sim,'_run_kernel',observe):
                r=ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,ORDERS[i],ARMS[b+1]))
            np.testing.assert_array_equal(bins[i,b,t].sum(0),r.spike_counts[st['kc']])
        np.testing.assert_array_equal(p.km,weights[i,b+1])
    np.savez_compressed(DEST/f'kc_train-{s}.npz',bins=bins,ids=st['kc'])
    print('verified',s,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(train,range(6)))
