"""Frozen two-column factorial. Rows identify background then donor."""
from dan_i1_recall import ARMS,DEST,Plasticity,ix,np,json,os,ProcessPoolExecutor


def hybrid(background,donor,cols):
    out=background.copy()
    out[:,cols]=donor[:,cols]
    return out


def probe(s,net,ref,state,labels,cols,ctx):
    mb=state['mbon']
    groups=dict(app=mb[state['app_local']],av=mb[state['av_local']],
                m7802210=mb[cols[:1]],m16797672=mb[cols[1:]],pdm=ctx.groups['PDM-DN'])
    result={}
    for odor in 'AB':
        ids=state['odor_'+odor.lower()]
        sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
        blank,signal=[ix.read_snapshot(s,'B+','paired',ref['parameters'],groups,net,
                    receptors=sides,odor=odor,indexed=True,square=True,blank=b) for b in (True,False)]
        result[odor]={k:signal[k]-blank[k] for k in (*groups,'valence')}
    return result


def replay(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    cols=json.loads((DEST.parent/'crossed_weights98/manifest.json').read_text())['columns']['i']
    net=ctx.network(s)
    assert [str(net.skids[i]) for i in st['mbon'][cols]]==['7802210','16797672']
    p=Plasticity(st['kc'],st['mbon'],st['dan'],st['modulation'],learn=False)
    stripped=p.attach(net)
    w={}
    for key,arm in zip('FR',ARMS[:2],strict=True):
        with np.load(DEST/f'{s}_{arm}.npz') as z:
            np.testing.assert_array_equal(z['weights'][0],p.km_initial)
            w[key]=z['weights'][-1]
    rows={}
    for a,b in ('FF','RR','FR','RF'):
        p.km[:]=hybrid(w[a],w[b],cols)
        r=probe(s,p.bake(stripped),ref,st,labels,cols,ctx)
        if a==b:
            arm=ARMS['FR'.index(a)]
            assert {o:r[o]['valence'] for o in 'AB'}==json.loads((DEST/f'{s}_{arm}.json').read_text())['readout']
        rows[a+b]=r
    return rows


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    with ProcessPoolExecutor(4) as pool:
        panel=list(pool.map(replay,range(6)))
    for k in ('valence','m7802210','m16797672','pdm'):
        for a,b in [('FF','FR'),('RF','RR'),('FF','RR')]:
            d=np.array([[r[a][o][k]-r[b][o][k] for o in 'AB'] for r in panel])
            print(k,a,b,d.mean(0),np.mean(d[:,1]-d[:,0]),d[:,1])
    (DEST/'exchange.json').write_text(json.dumps(panel,indent=2))
