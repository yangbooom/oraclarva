"""Check full L1 native matched training against archived Python movement graphs."""
from concurrent.futures import ProcessPoolExecutor
from check_native_conditioning import (prepare,build,compare,write_config,BrainStepper,
                                       np,Path,tempfile,subprocess,json,os,LOCAL)
from matched_a import graph_for,ix,DEST


def run(args):
    exe,root,s=args
    folder=root/str(s)
    meta,net,ctx,state,_=prepare(folder,s,'A+','paired')
    assert meta['neurons']==3066
    kc,mb=state['kc'],state['mbon']
    initial=net.weights[kc][:,mb].toarray()
    assert compare(subprocess.check_output([exe,folder,'--inspect']),{'km':initial})['exact']
    results=[]
    for group in ('A+','B+'):
        write_config(folder/'training.cfg',state,s,group,'paired',len(net.skids))
        for o in ('AB','BA'):
            flag='--matched-first' if o[0]==group[0] else '--matched-second'
            raw=subprocess.check_output([exe,folder,flag])
            path=graph_for(s,o,group)
            with np.load(DEST/f'{s}-{o}-{group}-1.npz') as z:
                assert z['graph'].item()==ix.base.digest(path)
                assert z['channels'].item()==ix.base.digest(folder/'brain.orn')
            trained=ix.restore(path,net,s)
            expected={'km':trained.weights[kc][:,mb].toarray()}
            brain=BrainStepper(trained,seed=s,background_hz=ctx.background_hz,
                               background_weight_mv=ctx.background_mv)
            for step,ids in enumerate((state['odor_a'],(),state['odor_b'],())):
                counts=brain.advance(100.,{int(i):150. for i in ids})
                for name,value in zip(('counts','voltage','conductance','refractory','ring','background_next'),
                                      (counts,*brain.state[:5]),strict=True):
                    expected[f'{step}/{name}']=value.copy()
            row=compare(raw,expected)
            row.update(seed=s,group=group,order=o,flag=flag,graph=ix.base.digest(path))
            results.append(row)
            print(s,group,o,row['exact'],list(row['differences'])[:2],flush=True)
    return results


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp,ProcessPoolExecutor(6) as pool:
        root=Path(tmp).resolve()
        exe=build(root)
        rows=[r for batch in pool.map(run,[(exe,root,s) for s in range(6)]) for r in batch]
    (DEST/'native_matched.json').write_text(json.dumps(rows,indent=2))
    assert len(rows)==24 and all(r['exact'] and r['fields']==25 for r in rows)
