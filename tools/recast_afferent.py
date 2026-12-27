"""Fork ORN excitation and background suppression in the post-cast interval."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tempfile
from pathlib import Path
import os
import json
import numpy as np
from observe_bilateral import prepare
from indexed_signal import GRAPHS
from recast_gain import DEST,FIRST,base,gate


def build(root):
    native=base.ROOT/'native'
    src=(native/'mobile_brain.cpp').read_text()
    for a,b in [('if (drive > 0)','if ((afferent_mask&1) && drive > 0)'),
                ('brain_.retention_[i] = factor;', 'brain_.retention_[i] = (afferent_mask&2) ? factor : 1.;')]:
        if src.count(a)!=1:
            raise ValueError(a)
        src=src.replace(a,b)
    (root/'brain.cpp').write_text('extern int afferent_mask;\n'+src)
    exe=root/'aff'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    '-DORACLARVA_PROBE_COUNTER','-DORACLARVA_PROBE_THIN','-I',native,
                    root/'brain.cpp',native/'lif_core.cpp',native/'mobile_plasticity.cpp',
                    native/'recast_afferent.cpp','-o',exe],check=True)
    return exe


def run(exe,root,r):
    s,l,g,side=(r[k] for k in ('seed','slot','group','side'))
    tag=f'{s}-{l}-{g}'
    graph=GRAPHS/f'{tag}.olb'
    channels=root/f'seed{s}/brain.orn'
    source=FIRST.parent/'hjk_replay98'
    with np.load(source/f'{tag}-0.npz') as z:
        blank=z['original'][:,:5]
    start=int(np.flatnonzero((read_cast(source,tag)))[0])+1
    stop=start+1000
    result=dict(tag=tag,start=start)
    for k,label in [(side,'high'),(-side,'low')]:
        with np.load(source/f'{tag}-{k}.npz') as z:
            original=z['original'][:stop,:5]
            c=z['concentration'][:stop]
        np.testing.assert_array_equal(original[:start],blank[:start])
        raw=subprocess.check_output([exe,graph,channels,str(start)],input=c.tobytes())
        counts=np.frombuffer(raw,np.int64).reshape(4,1000,5)
        np.testing.assert_array_equal(counts[0],blank[start:stop])
        np.testing.assert_array_equal(counts[3],original[start:])
        means=[gate(np.r_[blank[:start,4],x[:,4]])[start:].mean() for x in counts]
        result[label]=(np.array(means)-means[0]).tolist()
        np.savez_compressed(DEST/f'afferent-{tag}-{label}.npz',counts=counts,start=start)
    print(tag,flush=True)
    return result


def read_cast(source,tag):
    with np.load(source/f'{tag}-0.npz') as z:
        return z['original'][:,5:].any(1)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    rows=json.loads((FIRST.parent/'hjk_movement98/after_sweep.json').read_text())
    assert len(rows)==20
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=build(root)
        with ThreadPoolExecutor(3) as pool:
            data=list(pool.map(lambda r:run(exe,root,r),rows))
    (DEST/'afferent.json').write_text(json.dumps(data,indent=2))
    for arm in ('high','low'):
        x=np.array([r[arm] for r in data])
        print(arm,x.mean(0),np.sum(abs(x[:,1]-x[:,3])<abs(x[:,1])),np.sum(x[:,1]==x[:,3]))
