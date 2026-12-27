"""Replay independent post-cycle probes and a matched two-column restoration."""
from dan_i1_timing import DEST,Plasticity,ix,readout,np,json,os,ProcessPoolExecutor

ARMS=('forward','backward','unpaired')


def restore(w,cols):
    out=w[-1].copy()
    out[:,cols]=w[0][:,cols]
    return out


def replay(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    manifest=json.loads((DEST.parent/'crossed_weights98/manifest.json').read_text())
    cols=manifest['columns']['i']
    net=ctx.network(s)
    assert [str(net.skids[i]) for i in state['mbon'][cols]]==['7802210','16797672']
    p=Plasticity(state['kc'],state['mbon'],state['dan'],state['modulation'],learn=False)
    stripped=p.attach(net)
    rows={}
    for arm in ARMS:
        with np.load(DEST/f'{s}_{arm}.npz') as z:
            w=z['weights']
        np.testing.assert_array_equal(p.km_initial,w[0])
        rows[arm]=[]
        for weights in [*w[1:],restore(w,cols)]:
            p.km[:]=weights
            rows[arm].append(readout(s,p.bake(stripped),ref,state,labels))
        assert rows[arm][2]==json.loads((DEST/f'{s}_{arm}.json').read_text())['readout']
    return rows


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    with ProcessPoolExecutor(4) as pool:
        panel=list(pool.map(replay,range(6)))
    for odor in 'BA':
        for arm in ARMS[:2]:
            d=np.array([[x[odor]-y[odor] for x,y in zip(r[arm],r['unpaired'],strict=True)] for r in panel])
            assert d.shape==(6,4) and np.isfinite(d).all()
            print(odor,arm,d.mean(0),(d>0).sum(0))
    (DEST/'cycle_recall.json').write_text(json.dumps(panel,indent=2))
