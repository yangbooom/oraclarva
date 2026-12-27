"""Single-branch lesion after the first endogenous cast, B paired panel."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import subprocess
import os
import json
import shutil
import numpy as np
from observe_bilateral import prepare
from indexed_signal import FIRST,SECOND,GRAPHS,base
from audit_first_heading import classify
from hjk_mirror_prefix import first

DEST=FIRST.parent/'recast_lesion98'


def read(tag):
    s,l,g,k=tag
    root=(FIRST,SECOND)[l-1]/'intact/paired'
    with np.load(root/f'seed{s}/{g}B_{k}.npz') as z:
        x=z['trace']
    with np.load(FIRST.parent/f'hjk_replay98/{s}-{l}-{g}-{k}.npz') as z:
        y=z['original']
    np.testing.assert_array_equal(y[:,5:].any(1),x[:,45])
    return np.column_stack((x,y))


def screen(root):
    exe=root/'screen'
    native=base.ROOT/'native'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    *(native/f'{n}.cpp' for n in ('lif_core','mobile_cast','recast_screen')),'-o',exe],check=True)
    rows=[]
    for s in range(6):
        for slot,source in enumerate((FIRST,SECOND),1):
            meta=json.loads((source/f'intact/paired/{s}.json').read_text())
            for g in ('A+','B+'):
                graph=base.digest(GRAPHS/f'{s}-{slot}-{g}.olb')
                for k in (-1,1):
                    tag=(s,slot,g,k)
                    t,=[r for r in meta['trials'] if (r['group'],r['odor'],r['sign'])==(g,'B',k)]
                    folder=root/f'seed{s}'
                    assert t['graph']==graph and t['channels']==base.digest(folder/'brain.orn')
                    x=read(tag)
                    h=classify(x[:,:46],k)
                    assert h['y_um']==t['displacement_y_um']
                    tick=int(subprocess.check_output([exe,folder/'cast'],input=x[:,46:].astype(np.int64).tobytes()))
                    if tick>=0:
                        assert h['cast_tick']<tick
                    rows.append(dict(tag=tag,graph=graph,tick=tick,original=h))
    (DEST/'screen.json').write_text(json.dumps(rows,indent=2))
    print('divergences',sum(r['tick']>=0 for r in rows),flush=True)
    return rows


def run(job):
    exe,root,r=job
    s,l,g,k=r['tag']
    stem=f'{s}-{l}-{g}-{k}'
    folder=root/stem
    shutil.copytree(root/f'seed{s}',folder)
    shutil.copyfile(GRAPHS/f'{s}-{l}-{g}.olb',folder/'brain.olb')
    raw=subprocess.check_output([exe,folder,str(k*base.d.GRADIENT)])
    x=np.frombuffer(raw,np.float64).reshape(20000,53)
    ref=read(r['tag'])
    t=r['tick']
    np.testing.assert_array_equal(x[:t],ref[:t])
    np.testing.assert_array_equal(x[t,46:51],ref[t,46:51])
    assert first((x[:,51:]!=ref[:,51:]).any(1))==t
    np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
    r['cut']=classify(x[:,:46],k)
    r['xyz']=first((x[:,:39]!=ref[:,:39]).any(1))
    np.savez_compressed(DEST/f'{stem}.npz',trace=x)
    print(stem,t,r['xyz'],r['original']['center'],r['cut']['center'],flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        rows=screen(root)
        exe=base.build(root,counter=True,thin=True,driver='recast_lesion')
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run,[(exe,root,r) for r in rows if r['tick']>=0]))
    (DEST/'panel.json').write_text(json.dumps(rows,indent=2))
