"""Fully cross original sugar event patterns and reward slots, preserving other inputs."""
from matched_delay import OUT as GAP,ProcessPoolExecutor,sha256,patch,sim,ix,np,json,ORDERS,graph_for,os

OUT=GAP.parent/'sugar_cross98'


def train(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    net=ctx.network(s)
    kernel=sim._run_kernel
    records=json.loads((GAP/f'{s}.json').read_text())
    logs=[]
    for o in ORDERS:
        for g in ('A+','B+'):
            start=o.index(g[0])*70000
            tag=f'{s}-{o}-{g}'
            for donor in (g,'A+' if g=='B+' else 'B+'):
                r,=[v for v in records if (v['order'],v['group'])==(o,donor)]
                with np.load(GAP/f'{s}-{o}-{donor}.npz') as z:
                    hits=z['hits']
                assert hits.shape==(3,20000,4) and np.isin(hits,[0,1]).all()
                assert hits.sum((1,2)).tolist()==r['events']
                cycle=0
                def wrapped(*args):
                    nonlocal cycle
                    ids,p,w,lo,hi=args[11:16]
                    assert list(ids[6:14])==sorted(state['sugar'])*2 and np.all(w==w[0])
                    assert not set(ids[6:14])&set(np.r_[ids[:6],ids[14:]])
                    audit=np.zeros((100000,1+(len(net.skids)+63)//64),np.uint64)
                    kernel(*args,None,(False,True,start,hits[cycle],audit),start)
                    assert sha256(audit).hexdigest()==r['background_odor'][cycle]
                    cycle+=1
                with patch.object(sim,'_run_kernel',wrapped):
                    trained,n=ix.base.d.train_memory(net,ctx,state,s,g,'paired',second=bool(start),match_draws=True)
                assert cycle==3
                path=OUT/f'{tag}.olb'
                ix.base.export_graph(path,trained,ctx.background_hz,ctx.background_mv,s)
                if donor==g:
                    assert path.read_bytes()==graph_for(s,o,g).read_bytes()
                else:
                    assert (ix.restore(path,net,s).weights!=trained.weights).nnz==0
                    logs.append(dict(order=o,group=g,donor=donor,changed=n,events=sha256(hits).hexdigest(),
                                     graph=ix.base.digest(path),paired=ix.base.digest(graph_for(s,o,g))))
                    print(tag,n,flush=True)
    (OUT/f'{s}.json').write_text(json.dumps(logs,indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train,range(6)))
