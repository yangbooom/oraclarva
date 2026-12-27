"""Post-reset, pre-trace-decay DAN state on the matched diagonal trials."""
from acquisition_gate import (OUT, ix, np, os, restore, Path, tempfile, ORDERS,
                              ARMS, schedule, ProcessPoolExecutor, brain_sim, patch, DEST)


def run(s):
    ref, ctx, _ = ix.base.d.load_reference()
    ix.setup(ref['fit'], ref['parameters'])
    st = ix.learned.cond._S
    net = ctx.network(s)
    with tempfile.TemporaryDirectory() as tmp:
        p, stripped, _ = restore(s,'AB','A+',net,ctx,st,Path(tmp)/'ref.olb')
    j = list(map(str,net.skids)).index('7057894')
    d, = np.flatnonzero(st['dan']==j)
    expected = np.concatenate([np.load(OUT/f'{k}gate{s}.npz')['gates'][s]
                               for k in ('omit_', '')],axis=1)
    target = np.load(DEST/f'{s}.npz')['weights']
    gates = np.zeros_like(expected)
    connected = (p.modulation[:,st['av_local']]>0) @ (p.km_initial[:,st['av_local']].T!=0)
    kernel = brain_sim._run_kernel
    traces = np.empty((2,3,3,100000,4))
    for i,b in np.ndindex(2,3):
        p.km[:] = p.km_initial
        for t in range(3):
            log = traces[i,b,t]
            def observe(*args):
                kernel(*args,gate_probe=(gates[i,b,t],connected),voltage_probe=(j,log))
                assert args[3] > 0 and (log[:,1]==args[3]).sum()==args[-3][j]
                assert log[:,3].max()==expected[i,b,t,0,d]
                assert (log[:,3]>8).sum()==expected[i,b,t,1,d]
            with patch.object(brain_sim,'_run_kernel',observe):
                ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,ORDERS[i],ARMS[b]))
        np.testing.assert_array_equal(p.km,target[i,b])
    np.testing.assert_array_equal(gates,expected)
    np.savez_compressed(OUT/f'voltage{s}.npz',traces=traces)
    print('verified',s,flush=True)


if __name__ == '__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,range(6)))
