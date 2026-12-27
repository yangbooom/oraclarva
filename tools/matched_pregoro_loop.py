"""Matched physical recall with Pre-goro3 removed only from the A6 readout."""
from matched_odor_cross import (DEST,A,SOURCE,ORDERS,GROUPS,graph_for,ix,np,json,
                                ThreadPoolExecutor,Path,subprocess,tempfile,shutil)
from pregoro_loop import remove_pair
from score_matched_a import contrasts,paired
from itertools import product
import os

OUT=DEST/'pair_cut'


def channels(folder,s,odor,ref,ctx,labels):
    ids=ix.learned.cond._S['odor_b']
    lr=([ix.learned._C['a_left'],ix.learned._C['a_right']] if odor=='A' else
        [np.sort(ids[labels[ids]%4==i]) for i in (1,2)])
    ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
    path=folder/'brain.orn'
    ix.base.export_channels(path,ch,ix.learned._C['steer'],ref['parameters'],s)
    digest=ix.base.digest(path)
    path.write_bytes(remove_pair(path.read_bytes(),(234,326)))
    return digest,ix.base.digest(path)


def run(exe,folder,s,odor,digests):
    records=json.loads((SOURCE/f'{s}.json').read_text())
    values={}
    for o,g,k in product(ORDERS,GROUPS,(-1,1)):
        name=f'{s}-{o}-{g}-{k}.npz'
        target=OUT/f'{odor}-{name}'
        graph=graph_for(s,o,g)
        digest=ix.base.digest(graph)
        r,=[v for v in records if (v['order'],v['arm'],v['sign'])==(o,g,k)]
        assert digest==r['graph']
        with np.load((A if odor=='A' else SOURCE)/name) as z:
            ref=z['trace']
            assert digests[0]==(str(z['channels']) if odor=='A' else r['channels'])
            if odor=='A':
                assert str(z['graph'])==digest
        if target.exists():
            with np.load(target) as z:
                assert str(z['graph'])==digest and str(z['channels'])==digests[1]
                x=z['trace']
        else:
            shutil.copyfile(graph,folder/'brain.olb')
            raw=subprocess.check_output([exe,folder,str(k*ix.base.d.GRADIENT)])
            x=np.frombuffer(raw,np.float64).reshape(20000,53)
        assert x.shape==(20000,53) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
        np.testing.assert_array_equal(x[0,:46],ref[0])
        if g=='omit':
            changed=np.flatnonzero((ref[:,:39]!=x[:,:39]).any(1))
            end=int(changed[0])+1 if len(changed) else len(x)
            stem=f'{s}-{o}-{k}-{g}-{odor}-{odor}.npz'
            with np.load(DEST/'forward_cells'/stem) as z:
                mask=~np.isin(z['ids'],(234,326))
                assert mask.sum()==27
                np.testing.assert_array_equal(x[:end,49],z['cells'][:end,mask].sum(1))
            with np.load(DEST/stem) as z:
                cols=[0,1,2,4,5,6]
                np.testing.assert_array_equal(x[:end,46:][:,cols],z['events'][:end,cols])
        if not target.exists():
            tmp=target.with_suffix('.partial.npz')
            np.savez_compressed(tmp,trace=x,graph=digest,channels=digests[1])
            tmp.replace(target)
        values[s,o,g,k]=float(x[-1,1:39:3].mean()*1e6)
    print(s,odor,flush=True)
    return values


def score(values):
    reports={}
    for sign in (0,-1,1):
        panels=[paired({k:v if sign in (0,k[-1]) else 0. for k,v in values[a].items()}) for a in 'AB']
        r=contrasts(*panels)
        reports[str(sign)]=r
        print(sign,r['A']['mean'],r['B']['mean'],r['joint'],r['supported'],flush=True)
    (OUT/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True,driver='research_timing')
        jobs=[]
        for a,s in product('AB',range(6)):
            base=ix.base.ROOT/f'data/local/research98/seed{s}'
            assert ix.base.verify(base)['seed']==s
            folder=root/f'{a}{s}'
            shutil.copytree(base,folder)
            jobs.append((a,pool.submit(run,exe,folder,s,a,channels(folder,s,a,ref,ctx,labels))))
        values={'A':{},'B':{}}
        for a,job in jobs:
            values[a].update(job.result())
        score(values)
