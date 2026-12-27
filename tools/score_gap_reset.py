"""Check j1 input loss and first-vs-second odor projection after KC trace reset."""
from gap_trace import OUT,ORDERS,np,ix,GAP,IDS
from score_gap_trace import read
from sugar_kc import OUT as SUGAR


def projection(w,spikes,j):
    return float((spikes[j].astype(float)-spikes[1-j])@w.sum(1))


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    kc=ix.learned.cond._S['kc']
    traces=[read(),read(OUT/'reset')]
    result=np.empty((6,2,2,2,2))
    for s in range(6):
        net=ctx.network(s)
        ids=[net.skids.index(i) for i in IDS]
        def select(graph):
            return abs(graph.weights[kc][:,ids].toarray())
        initial=select(net)
        with np.load(SUGAR/f'kc{s}.npz') as z:
            np.testing.assert_array_equal(kc,z['kc'])
            spikes=z['spikes'][0]
        for j,e in np.ndindex(2,2):
            o=ORDERS[j]
            for a,p in enumerate([GAP/f'{s}-{o}-{o[e]}+.olb',OUT/'reset'/f'{s}-{o}-{e}.olb']):
                loss=initial-select(ix.restore(p,net,s))
                assert loss.min()>=0
                np.testing.assert_allclose(loss.sum(),traces[a][s,j,e,:,:,7].sum(),atol=1e-8,rtol=0)
                result[s,j,e,a]=loss.sum(),projection(loss,spikes,j)
    assert not traces[1][:,:,2,:,:,7].any()
    y=result.mean(2)
    print('means by order, intervention, metric',y.mean(0))
    print('joint reductions',((y[:,:,0]>y[:,:,1]).all(1)).sum(0))
    print('first minus second',y[:,:,:,1].round(1))
    np.savez_compressed(OUT/'reset/report.npz',metrics=result)


if __name__=='__main__':
    main()
