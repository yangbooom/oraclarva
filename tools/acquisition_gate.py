"""Audit DAN credit in the same crossed ten-slot acquisition panel."""
from balanced_valence import DEST
from acquisition_cross import (OUT, ix, np, os, restore, Path, tempfile, ORDERS,
                               ARMS, schedule, ProcessPoolExecutor)
from oraclarva import brain_sim
from unittest.mock import patch


def run(s, omit=False):
    ref, ctx, _ = ix.base.d.load_reference()
    ix.setup(ref['fit'], ref['parameters'])
    st = ix.learned.cond._S
    net = ctx.network(s)
    with tempfile.TemporaryDirectory() as tmp:
        p, stripped, _ = restore(s,'AB','A+',net,ctx,st,Path(tmp)/'ref.olb')
    assert p.da_threshold == 8
    target = np.load(OUT/f'{s}.npz')['weights']
    if omit:
        target = np.load(DEST/f'{s}.npz')['weights'][:,0]
    arms = (ARMS[0],) if omit else ARMS[1:3]
    av = st['av_local']
    nd = len(st['dan'])
    gates = np.zeros((6,2,len(arms),3,3,nd))
    credits = np.zeros((6,2,len(arms),nd,len(p.km),len(av)))
    connected = (p.modulation[:,av]>0) @ (p.km_initial[:,av].T!=0)
    kernel = brain_sim._run_kernel
    for r,i,b in np.ndindex(6,2,len(arms)):
        p.km[:] = p.km_initial
        credit = np.zeros((nd,*p.km.shape))
        for t in range(3):
            def observe(*args):
                return kernel(*args, gate_probe=(gates[r,i,b,t],connected), credit_probe=credit)
            with patch.object(brain_sim,'_run_kernel',observe):
                ix.base.d.cond.simulate(stripped,10000.,seed=r*100+t,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                    **schedule(st,ORDERS[i],arms[b]))
        if not omit or r == s:
            np.testing.assert_array_equal(p.km,target[i] if omit else target[r,i,b])
        np.testing.assert_allclose(credit.sum(0),p.km-p.km_initial,atol=1e-10,rtol=1e-10)
        credits[r,i,b] = credit[:,:,av]
    prefix = 'omit_gate' if omit else 'gate'
    np.savez_compressed(OUT/f'{prefix}{s}.npz', gates=gates, credits=credits,
                        ids=np.asarray(net.skids)[st['dan']], eligible=connected.any(1))
    print('verified',s,flush=True)


if __name__ == '__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--omit",action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,range(6),[args.omit]*6))
