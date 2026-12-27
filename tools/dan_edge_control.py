"""Diagnostic omission and paired trials after removing one afferent to DAN-i1."""
from dataclasses import replace
from acquisition_gate import (OUT, ix, np, os, restore, Path, tempfile, ORDERS,
                              ARMS, schedule, ProcessPoolExecutor, brain_sim, patch)


def run(s):
    ref, ctx, _ = ix.base.d.load_reference()
    ix.setup(ref['fit'], ref['parameters'])
    st = ix.learned.cond._S
    net = ctx.network(s)
    with tempfile.TemporaryDirectory() as tmp:
        p, stripped, _ = restore(s,'AB','A+',net,ctx,st,Path(tmp)/'ref.olb')
    ids = list(map(str,net.skids))
    a,j = ids.index('17176866'),ids.index('7057894')
    w = stripped.weights.copy()
    assert w[a,j] != 0
    w[a,j] = 0
    assert (w != stripped.weights).nnz == 1
    cut = replace(stripped,weights=w)
    expected = np.concatenate([np.load(OUT/f'{k}gate{s}.npz')['gates'][s]
                               for k in ('omit_', '')],axis=1)
    gates = np.zeros_like(expected)
    connected = (p.modulation[:,st['av_local']]>0) @ (p.km_initial[:,st['av_local']].T!=0)
    kernel = brain_sim._run_kernel
    weights = np.zeros((2,3,*p.km.shape))
    for i,b in np.ndindex(2,3):
        p.km[:] = p.km_initial
        for t in range(3):
            def observe(*args):
                return kernel(*args,gate_probe=(gates[i,b,t],connected))
            with patch.object(brain_sim,'_run_kernel',observe):
                ix.base.d.cond.simulate(cut,10000.,seed=s*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,ORDERS[i],ARMS[b]))
        weights[i,b] = p.km
    d, = np.flatnonzero(st['dan']==j)
    np.savez_compressed(OUT/f'cut{s}.npz',gates=gates,weights=weights)
    return s, [x[...,1,d].sum(2).astype(int).tolist() for x in (expected,gates)]


if __name__ == '__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(run,range(6)):
            print(row)
