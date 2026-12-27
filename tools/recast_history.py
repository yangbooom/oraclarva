"""Counterfactual sensory histories at matched native neural states."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from recast_lesion import DEST,FIRST,GRAPHS,base,prepare,first


def build(root):
    native=base.ROOT/'native'
    src=(native/'mobile_brain.cpp').read_text()
    replacements=[
        ('if (drive > 0)','if (!neutral && drive > 0)'),
        ('g_[item.neuron] += 68.75;', '{ g_[item.neuron] += 68.75; ++added; }'),
        ('if (retention_[i] == 1. ||','if (neutral || retention_[i] == 1. ||'),
        ('g_[i] += bg_weight_;','g_[i] += bg_weight_;\n#ifdef ORACLARVA_PROBE_THIN\n        else ++suppressed;\n#endif')]
    for old,new in replacements:
        if src.count(old)!=(2 if '68.75' in old else 1):
            raise ValueError(old)
        src=src.replace(old,new,1)
    (root/'instrument.cpp').write_text('extern bool neutral; extern int added,suppressed;\n'+src)
    exe=root/'history'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    '-DORACLARVA_PROBE_COUNTER','-DORACLARVA_PROBE_THIN','-I',native,
                    root/'instrument.cpp',*(native/f'{f}.cpp' for f in ('lif_core','mobile_cast','mobile_plasticity','recast_history')),
                    '-o',exe],check=True)
    return exe


def interval(casts,n):
    stop=int(casts[1])+1 if len(casts)>1 else n
    return max(int(casts[0])+1,stop-1000),stop


def run(exe,root,r):
    s,l,g,k=r['tag']
    tag=f'{s}-{l}-{g}'
    graph=GRAPHS/f'{tag}.olb'
    assert base.digest(graph)==r['graph']
    with np.load(FIRST.parent/f'hjk_replay98/{tag}-{k}.npz') as z:
        x,c=z['original'],z['concentration']
    casts=np.flatnonzero(x[:,5:].any(1))
    start,stop=interval(casts,len(x))
    data=subprocess.check_output([exe,root/f'seed{s}',graph,str(start),str(stop)],input=c[:stop].tobytes())
    a=np.frombuffer(data,np.int64).reshape(-1,9)
    np.testing.assert_array_equal(a[:stop,:7],x[:stop])
    trial=a[start:].reshape(3,stop-start,9)
    assert not trial[2,:,7:].any()
    y=trial[0]
    row=dict(tag=tag,recovered=r['original']['center']==1,first=int(casts[0]),start=start,stop=stop,
             latency=int(casts[1]-casts[0]) if len(casts)>1 else None,
             zero_ms=int((c[start:stop]==0).all(1).sum()),constant=bool((c[start:stop]==c[start-1]).all()),
             added=int(y[:,7].sum()),suppressed=int(y[:,8].sum()))
    for label,b in zip(('hold','neutral'),trial[1:]):
        diff=b!=y
        row[label]=dict(cast=first(diff[:,5:7].any(1)),pdm=first(diff[:,4]),dn=first(diff[:,:5].any(1)))
    print(tag,row['latency'],row['added'],row['suppressed'],row['neutral']['cast'],flush=True)
    return row


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    rows=[r for r in json.loads((DEST/'panel.json').read_text()) if r['original']['first5']==-1]
    assert len(rows)==20
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=build(root)
        with ThreadPoolExecutor(4) as pool:
            results=list(pool.map(lambda r:run(exe,root,r),rows))
    (DEST/'history.json').write_text(json.dumps(results,indent=2))
