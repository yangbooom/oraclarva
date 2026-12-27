"""Frozen reward-stage retrieval with crossed training and omission orders."""
from matched_retention import OUT,ORDERS,ix,np,product,restore,tempfile,Path,ProcessPoolExecutor,os
from matched_training import OUT as TRAIN,NAMES,json
from probe_memory_stages import evaluate
import hashlib

PHASES=('naive','trained','retained','AB','BA','rest','AB_retrained','BA_retrained','rest_retrained',
        'AB_no_sugar','BA_no_sugar','rest_no_sugar')


def archived(s):
    rows=json.loads((TRAIN/f'{s}.json').read_text())
    x=np.empty((2,2,2,len(NAMES)))
    for i,j,k in np.ndindex(2,2,2):
        g='AB'[j]+'+'
        slot=ORDERS[i].index(g[0])+1
        row,=[r for r in rows if (r['mode'],r['group'],r['slot'],r['odor'])==('square',g,slot,'AB'[k])]
        assert row['seed']==s and row['graph']==ix.base.digest(TRAIN/f'{s}-{slot}-{g}.olb')
        x[i,j,k]=[row[n] for n in NAMES]
    return x


def probe(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    groups=dict(app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    cache={}
    values=np.empty((2,2,len(PHASES),2,len(NAMES)))
    with tempfile.TemporaryDirectory() as folder:
        for i,j in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[j]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,Path(folder)/'roundtrip.olb')
            with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                assert str(z['graph'])==digest
                np.testing.assert_array_equal(z['naive'],p.km_initial)
                np.testing.assert_array_equal(z['trained'],p.km)
                for phase,name in enumerate(PHASES):
                    w=z[name]
                    assert w.shape==p.km.shape and np.isfinite(w).all()
                    key=hashlib.sha256(w.tobytes()).digest()
                    if key not in cache:
                        p.km[:]=w
                        network=p.bake(stripped)
                        args=(s,g,'paired',ref['parameters'],groups,network)
                        blank=ix.read_snapshot(*args,indexed=True,blank=True)
                        pair=[]
                        for odor in 'AB':
                            ids=st['odor_'+odor.lower()]
                            sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                            r=ix.read_snapshot(*args,indexed=True,square=True,odor=odor,receptors=sides)
                            pair.append([r[n]-blank[n] for n in NAMES])
                        cache[key]=pair
                    values[i,j,phase]=cache[key]
    np.testing.assert_array_equal(values[:,:,1],archived(s))
    np.savez_compressed(OUT/f'probe-{s}.npz',values=values,phases=PHASES,names=NAMES)
    print('read',s,len(cache),flush=True)
    return values


def paired(x):
    if x.shape!=(6,2,2,len(PHASES),2,len(NAMES)) or not np.isfinite(x).all():
        raise ValueError('incomplete panel')
    delta=x[:,:,0]-x[:,:,1]
    delta[:,:,:,1]*=-1
    return delta.mean(1)


def summarize(x):
    delta=paired(x)
    np.testing.assert_array_equal(delta[:,0],0)
    report={}
    for label,v in [('A',delta[:,:,0,0]),('B',delta[:,:,1,0]),('combined',delta[:,:,:,0].mean(2))]:
        stages=dict(zip(PHASES,v.T))
        result={}
        for arm in ('AB','BA','both'):
            orders=ORDERS if arm=='both' else (arm,)
            scores=[dict(trained=float(stages['trained'][s]),retained=float(stages['retained'][s]),
                         rest=float(stages['rest'][s]),
                         omission=float(np.mean([stages[o][s] for o in orders])),
                         retrained=float(np.mean([stages[o+'_retrained'][s] for o in orders])))
                    for s in range(6)]
            sugar=np.mean([stages[o+'_retrained']-stages[o+'_no_sugar'] for o in orders],axis=0)
            result[arm]=dict(scores=scores,tests=evaluate(scores),
                             sugar=dict(seed=sugar.tolist(),mean=float(sugar.mean()),
                                        positive=int((sugar>0).sum()),
                                        passed=bool((sugar>0).sum()>=5 and sugar.mean()>0)))
        report[label]=result
    return report


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        x=np.stack(list(pool.map(probe,range(6))))
    report=summarize(x)
    (OUT/'neural.json').write_text(json.dumps(report,indent=2))
    for label,v in report.items():
        print(label,[(name,round(t['mean'],4),t['positive']) for name,t in v['both']['tests'].items()])
