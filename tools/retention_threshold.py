"""Single fixed DAN threshold from naive acquisition through retraining."""
from score_matched_retention import (OUT,ORDERS,ix,np,restore,tempfile,Path,ProcessPoolExecutor,
                                    os,NAMES,PHASES,hashlib,json,summarize)
from matched_retention import schedule
from unittest.mock import patch

DEST=OUT/'threshold6'


def run(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    d=ix.base.d
    groups=dict(app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    cache={}
    values=np.empty((2,2,len(PHASES),2,len(NAMES)))
    controls=np.empty((2,2,2,len(NAMES)))
    counts=[]
    def read(network):
        args=(s,'A+','paired',ref['parameters'],groups,network)
        blank=ix.read_snapshot(*args,indexed=True,blank=True)
        pair=[]
        for odor in 'AB':
            ids=st['odor_'+odor.lower()]
            sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
            r=ix.read_snapshot(*args,indexed=True,square=True,odor=odor,receptors=sides)
            pair.append([r[n]-blank[n] for n in NAMES])
        return np.array(pair)
    with tempfile.TemporaryDirectory() as folder:
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,Path(folder)/'base.olb')
            assert p.da_threshold==8
            def expose(trial,ms,**kw):
                d.cond.simulate(stripped,ms,seed=s*100+trial,plasticity=p,
                    background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,**kw)
            def block(start,order,reward=None,rest=False):
                for t in range(start,start+3):
                    expose(t,10000.,**schedule(st,order,reward,rest))
            ref_km=p.km.copy()
            p.km[:]=p.km_initial
            block(0,o,g)
            np.testing.assert_array_equal(p.km,ref_km)
            p.da_threshold=6.
            p.km[:]=p.km_initial
            block(0,o,g)
            states=dict(naive=p.km_initial.copy(),trained=p.km.copy())
            expose(30,20000.)
            states['retained']=p.km.copy()
            for arm in (*ORDERS,'rest'):
                p.km[:]=states['retained']
                block(31,o if arm=='rest' else arm,rest=arm=='rest')
                states[arm]=p.km.copy()
                for suffix,reward in (('_retrained',g),('_no_sugar',None)):
                    p.km[:]=states[arm]
                    block(34,o,reward)
                    states[arm+suffix]=p.km.copy()
            counts.append([int(np.count_nonzero(states[a]!=states[b_])) for a,b_ in
                           [('trained','retained'),('retained','rest'),('retained','AB'),('retained','BA')]])
            np.savez_compressed(DEST/f'{s}-{o}-{g}.npz',**states)
            for h,name in enumerate(PHASES):
                p.km[:]=states[name]
                key=hashlib.sha256(p.km.tobytes()).digest()
                if key not in cache:
                    cache[key]=read(p.bake(stripped))
                values[i,b,h]=cache[key]
        for j,threshold in enumerate((8.,6.)):
            with patch.object(d,'THRESHOLD',threshold):
                for i,g in enumerate(('A+','B+')):
                    network,_=d.train_memory(net,ctx,st,s,g,'unpaired')
                    controls[j,i]=read(network)
    np.savez_compressed(DEST/f'probe-{s}.npz',values=values,controls=controls,counts=counts)
    print(s,counts,flush=True)
    return values,controls


def specificity(values,ctrl):
    # First odor rewarded: AB A+ vs BA B+, same order contrasts in the unpaired arm.
    paired=values[:,0,0,1,:,0]-values[:,1,1,1,:,0]
    blank=ctrl[:,0,:,0]-ctrl[:,1,:,0]
    x=(paired-blank)*[1,-1]
    return dict(mean=x.mean(0).tolist(),positive=(x>0).sum(0).tolist(),seed=x.tolist())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        values,controls=map(np.stack,zip(*pool.map(run,range(6))))
    base=np.stack([np.load(OUT/f'probe-{s}.npz')['values'] for s in range(6)])
    result=summarize(values)
    result['specificity']=[specificity(v,controls[:,j]) for j,v in enumerate((base,values))]
    (DEST/'neural.json').write_text(json.dumps(result,indent=2))
    print(result['specificity'])
