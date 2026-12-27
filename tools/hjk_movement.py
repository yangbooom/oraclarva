"""Reciprocal B test after joint h, j, k restoration. No online intervention."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import numpy as np
from probe_hjk_restore import SOURCE, balance, ix, reset
from indexed_kinematics import components
from uniform_order import first

DEST=SOURCE.parent/'hjk_movement98'


def prepare(work,s,*,cut_forward=False):
    d=ix.base.d
    ref,ctx,labels=d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    cols=[i for k in 'hjk' for i in manifest['columns'][k]]
    if len(set(cols))!=8:
        raise ValueError('target changed')
    folder=ix.base.ROOT/f'data/local/research98/seed{s}'
    spec=ix.base.verify(folder)
    if spec['seed']!=s:
        raise ValueError('seed mismatch')
    for name in spec['files']:
        if name not in ('brain.olb','brain.orn'):
            shutil.copyfile(folder/name,work/name)
    net=ctx.network(s)
    kc,mb=state['kc'],state['mbon']
    for k,ids in [('kc',kc),('mbon',mb)]:
        if [net.skids[i] for i in ids]!=manifest[k]:
            raise ValueError('wrong cell order')
    ids=state['odor_b']
    l,r=(np.sort(ids[labels[ids]%4==bit]) for bit in (1,2))
    channels=ix.base.SimpleNamespace(state=dict(odor_left=l,odor_right=r),groups=ctx.groups)
    ix.base.export_channels(work/'brain.orn',channels,d.crawl.nav.steering_groups(ctx),ref['parameters'],s)
    with np.load(SOURCE/f'seed{s}.npz') as m:
        np.testing.assert_array_equal(net.weights[kc][:,mb].toarray(),m['initial'])
        for slot,root in enumerate((ix.FIRST,ix.SECOND),1):
            meta=json.loads((root/'intact/paired'/f'{s}.json').read_text())
            for g in ('A+','B+'):
                path=ix.GRAPHS/f'{s}-{slot}-{g}.olb'
                key=f'{slot}{g[0]}'
                graph=ix.base.digest(path)
                if graph!=manifest['graphs'][s][key]:
                    raise ValueError('graph drift')
                orig=ix.restore(path,net,s)
                np.testing.assert_array_equal(orig.weights[kc][:,mb].toarray(),m[key])
                if cut_forward:
                    from relay_cross import ablate, IDS
                    assert [int(net.skids[i]) for i in IDS]==[17379420,17537254]
                    weights,n=ablate(orig.weights,ctx.groups['dVNC_to_A8_A9'])
                    assert n==4
                    np.testing.assert_array_equal(weights[kc][:,mb].toarray(),m[key])
                else:
                    weights,n=reset(orig.weights,kc,mb,cols,m['initial'])
                target=work/f'{slot}{g}.olb'
                ix.base.export_graph(target,replace(orig,weights=weights),ctx.background_hz,ctx.background_mv,s)
                for t in meta['trials']:
                    if t['group']==g and t['odor']=='B':
                        if graph!=t['graph'] or ix.base.digest(work/'brain.orn')!=t['channels']:
                            raise ValueError('mismatched trial')
                        yield (root,slot,g,n,t,target)


def run(job):
    exe,work,s,jobs=job
    rows=[]
    for root,slot,g,n,t,target in jobs:
        sign=t['sign']
        shutil.copyfile(target,work/'brain.olb')
        raw=subprocess.check_output([exe,work,'20000',str(sign*ix.base.d.GRADIENT)])
        x=np.frombuffer(raw,np.float64).reshape(20000,46)
        with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{sign}.npz') as z:
            old=z['trace']
        if ix.base.displacement_y_um(old)!=t['displacement_y_um']:
            raise ValueError('reference drift')
        rows.append(dict(seed=s,slot=slot,group=g,sign=sign,changed=n,graph=ix.base.digest(target),
                         original=components(old),restored=components(x),
                         first_ms=first((old[:,:39]!=x[:,:39]).any(1))))
        np.savez_compressed(DEST/f'{s}-{slot}-{g}-{sign}.npz',trace=x)
    (DEST/f'{s}.json').write_text(json.dumps(rows,indent=2))
    print('seed',s,flush=True)


def report():
    rows=[r for s in range(6) for r in json.loads((DEST/f'{s}.json').read_text())]
    data={(r['seed'],r['slot'],r['group'],r['sign']):r for r in rows}
    if len(data)!=48 or len(rows)!=48:
        raise ValueError('incomplete movement panel')
    for k,r in data.items():
        other=data[(*k[:3],-k[3])]
        if (r['graph'],r['changed'])!=(other['graph'],other['changed']):
            raise ValueError('gradient mismatch')
    result={}
    for key in rows[0]['original']:
        res={}
        for arm in ('original','restored'):
            res[arm]=balance({(s,i,g):r[arm][key]-data[s,i,g,-1][arm][key]
                              for (s,i,g,k),r in data.items() if k==1})
        res['effect']=res['original']-res['restored']
        result[key]={k:v.tolist() for k,v in res.items()}
    expected=json.loads((ix.SECOND/'report.json').read_text())['B']['values']
    np.testing.assert_allclose(result['center']['original'],expected,rtol=0,atol=1e-10)
    return dict(scores=result,different=sum(r['first_ms'] is not None for r in rows),
                changes=sum(r['changed'] for r in rows if r['sign']==1))


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('set PYTHONHASHSEED=0')
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            if (DEST/f'{s}.json').exists():
                continue
            work=root/str(s)
            work.mkdir()
            jobs.append((exe,work,s,list(prepare(work,s))))
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(run,jobs))
    result=report()
    (DEST/'report.json').write_text(json.dumps(result,indent=2))
    print(result['scores']['center'],result['different'],result['changes'])
