"""Replay exactly the same reinforcement events between the two odor windows."""
from balanced_valence import (DEST,ORDERS,ARMS,ix,np,os,restore,Path,tempfile,
                              schedule,ProcessPoolExecutor,NAMES,score)
from matched_delay import sim,patch,sha256


def run(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    groups=dict(app=st['mbon'][st['app_local']],av=st['mbon'][st['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    with tempfile.TemporaryDirectory() as tmp:
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,Path(tmp)/'ref.olb')
    with np.load(DEST/f'{s}.npz') as z:
        weights=z['weights']
        values=z['values']
    hits=np.zeros((2,4,3,20000,10),np.uint8)
    hashes=np.empty((2,4,3),dtype='U64')
    kernel=sim._run_kernel
    for i,j in np.ndindex(2,4):
        o,g=ORDERS[i],ARMS[1+j]
        start=70000*o.index(g[-1])
        active=set(st[g[:-1]])
        for shift,target in ((False,start),(True,start),(True,35000)):
            p.km[:]=p.km_initial
            for t in range(3):
                def observe(*args):
                    ids,prob,w,lo,hi=args[11:16]
                    assert len(ids)==32 and set(ids[6:16])==set(st['sugar'])|set(st['punish'])
                    assert set(ids[6:26][prob[6:26]>0])==active and np.all(w==w[0])
                    assert not set(ids[6:16])&set(np.r_[ids[:6],ids[26:]])
                    audit=np.zeros((100000,1+(len(net.skids)+63)//64),np.uint64)
                    kernel(*args,None,(not shift,shift,start,hits[i,j,t],audit),target)
                    digest=sha256(audit).hexdigest()
                    if shift: assert hashes[i,j,t]==digest
                    else: hashes[i,j,t]=digest
                with patch.object(sim,'_run_kernel',observe):
                    ix.base.d.cond.simulate(stripped,10000.,seed=s*100+t,plasticity=p,
                        background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                        **schedule(st,o,g))
            if target==start:
                np.testing.assert_array_equal(p.km,weights[i,j+1])
        weights[i,j+1]=p.km
        args=(s,'A+','paired',ref['parameters'],groups,p.bake(stripped))
        for h,a in enumerate('AB-'):
            if a=='-':
                r=ix.read_snapshot(*args,indexed=True,blank=True)
            else:
                ids=st['odor_'+a.lower()]
                sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                r=ix.read_snapshot(*args,indexed=True,square=True,odor=a,receptors=sides)
            values[i,j+1,h]=[r[k] for k in NAMES]
    assert (hashes==hashes[:,:1]).all()
    np.savez_compressed(DEST/f'gap-{s}.npz',values=values,weights=weights,hits=hits,hashes=hashes)
    print('gap',s,flush=True)
    return values


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(int(os.environ.get('GAP_WORKERS','1'))) as pool:
        y=np.stack(list(pool.map(run,range(6))))
    paired=np.stack([np.load(DEST/f'{s}.npz')['values'] for s in range(6)])
    for v in (score(y),score(paired)-score(y)):
        a=v[...,0]
        print(a.mean(0),(a>0).all(2).sum(0),(a>0).all((1,2)).sum())
