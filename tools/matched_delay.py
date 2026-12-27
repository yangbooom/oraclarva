"""Yoke sugar events and background schedules across paired and gap training."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from unittest.mock import patch
import oraclarva.brain_sim as sim
from matched_a import DEST as A,ix,np,json,ORDERS,graph_for,os,Path,tempfile,subprocess,shutil

OUT=A.parent/'matched_delay98'


def train(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    net=ctx.network(s)
    kernel=sim._run_kernel
    logs=[]
    for o in ORDERS:
        for g in ('A+','B+'):
            second=o.index(g[0])==1
            start=70000 if second else 0
            hits=np.zeros((3,20000,4),np.uint8)
            saved=[]
            for shift in (False,True):
                cycle=0
                def wrapped(*args):
                    nonlocal cycle
                    ids,p,w,lo,hi=args[11:16]
                    sugar=sorted(state['sugar'])
                    assert args[0]==0 and args[1]==100000 and len(ids)==20 and len(sugar)==4
                    assert list(ids[6:14])==sugar*2
                    assert not set(sugar)&set(np.r_[ids[:6],ids[14:]])
                    assert np.all(lo[6:10]==0) and np.all(lo[10:14]==70000)
                    assert np.all(hi[6:14]-lo[6:14]==20000)
                    assert np.array_equal(p[6:14]>0,lo[6:14]==start)
                    assert np.all(w==w[0])
                    audit=np.zeros((100000,1+(len(net.skids)+63)//64),np.uint64)
                    kernel(*args,None,(not shift,shift,start,hits[cycle],audit))
                    digest=sha256(audit).hexdigest()
                    if not shift:
                        saved.append(digest)
                    else:
                        assert saved[cycle]==digest
                    cycle+=1
                with patch.object(sim,'_run_kernel',wrapped):
                    trained,n=ix.base.d.train_memory(net,ctx,state,s,g,'paired',second=second,match_draws=True)
                assert cycle==3
                path=OUT/f'{s}-{o}-{g}.olb'
                ix.base.export_graph(path,trained,ctx.background_hz,ctx.background_mv,s)
                if not shift:
                    assert path.read_bytes()==graph_for(s,o,g).read_bytes()
                else:
                    assert (ix.restore(path,net,s).weights!=trained.weights).nnz==0
            np.savez_compressed(OUT/f'{s}-{o}-{g}.npz',hits=hits)
            logs.append(dict(order=o,group=g,changed=n,events=hits.sum((1,2)).tolist(),background_odor=saved,
                             graph=ix.base.digest(path),paired=ix.base.digest(graph_for(s,o,g))))
            print(s,o,g,logs[-1]['events'],flush=True)
    (OUT/f'{s}.json').write_text(json.dumps(logs,indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    train(0)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(train,range(1,6)))
