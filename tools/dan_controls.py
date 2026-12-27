"""Block modulation alone at acquisition, keeping all synaptic transmission intact."""
from dan_credit import OUT, DEST, ORDERS, ix, np, restore, tempfile, Path, schedule, ProcessPoolExecutor

IDS=(7057894,4884579)


def run(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    ids=[int(net.skids[k]) for k in st['dan']]
    with np.load(DEST/'sensory_raw.npz') as z:
        x=z['counts'][0,s,...,6:]
    n=(x[...,:2,:].mean(-2)-x[...,2,:]).mean((1,3))
    result=np.zeros((3,2,2))
    changed=np.zeros((3,2,2),int)
    with tempfile.TemporaryDirectory() as tmp:
        for i,o in enumerate(ORDERS):
            for b,g in enumerate(('A+','B+')):
                p,stripped,_=restore(s,o,g,net,ctx,st,Path(tmp)/'graph.olb')
                mod=p.modulation.copy()
                for j,cut in enumerate((IDS[:1],IDS[1:],IDS)):
                    p.km[:]=p.km_initial
                    p.modulation[:]=mod
                    p.modulation[[ids.index(k) for k in cut]]=0
                    for t in range(3):
                        ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                            background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                            **schedule(st,o,g))
                    delta=p.km-p.km_initial
                    changed[j,i,b]=np.count_nonzero(delta)
                    v=n[i]@delta
                    result[j,i]+=(-1)**b*(v[:,st['app_local']].mean(-1)-v[:,st['av_local']].mean(-1))*[1,-1]
                p.modulation[:]=mod
    return result,changed


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(run,range(6)))
    y,changed=map(np.stack,zip(*rows))
    with np.load(DEST/'dan_credit.npz') as z:
        x=z['credit']
        ids=z['skids'].tolist()
    total=x.sum(2)
    expected=np.stack([total-x[:,:,ids.index(k)] for k in IDS]+[total-x[:,:,[ids.index(k) for k in IDS]].sum(2)],1)
    np.savez_compressed(DEST/'dan_controls.npz',observed=y,expected=expected,changed=changed)
    for j in range(3):
        v=y[:,j].mean(1)
        print(j,abs(y[:,j]-expected[:,j]).max(),changed[:,j].max(),v.mean(0),(v>0).sum(0))
