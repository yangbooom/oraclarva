"""Measure signed recurrent input arriving during each odor presentation."""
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
    assert j in st['dan'] and j not in st['mbon']
    w = stripped.weights[:,j].toarray().ravel()
    pre = np.flatnonzero(w)
    target = np.load(OUT/f'{s}.npz')['weights']
    omit = np.load(DEST/f'{s}.npz')['weights'][:,0]
    expected = np.concatenate([np.load(OUT/f'{k}gate{s}.npz')['gates']
                               for k in ('omit_', '')],axis=2)
    gates = np.zeros_like(expected)
    connected = (p.modulation[:,st['av_local']]>0) @ (p.km_initial[:,st['av_local']].T!=0)
    counts = np.zeros((6,2,3,3,2,len(pre)),dtype=np.int32)
    kernel = brain_sim._run_kernel
    for r,i,b in np.ndindex(6,2,3):
        p.km[:] = p.km_initial
        for t in range(3):
            def observe(*args):
                start,end,delay = args[:3]
                assert start == 0 and end == 100000 and 0 < delay < 20000
                last = np.zeros(len(pre),dtype=np.int64)
                for n,stop in enumerate((20000-delay,70000-delay,90000-delay,end)):
                    kernel(start,stop,*args[2:],gate_probe=(gates[r,i,b,t],connected))
                    current = args[-3][pre]
                    if n in (0,2):
                        counts[r,i,b,t,n//2] = current-last
                    last = current
                    start = stop
            with patch.object(brain_sim,'_run_kernel',observe):
                ix.base.d.cond.simulate(stripped,10000.,seed=r*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,ORDERS[i],ARMS[b]))
        if b or r==s:
            np.testing.assert_array_equal(p.km,target[r,i,b-1] if b else omit[i])
    np.testing.assert_array_equal(gates,expected)
    np.savez_compressed(OUT/f'arrivals{s}.npz', counts=counts, weights=w[pre],
                        ids=np.asarray(net.skids)[pre])
    print('verified',s,flush=True)


if __name__ == '__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,range(6)))
