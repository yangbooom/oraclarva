"""Closed-loop paired B assay with two outputs removed from the A6 pool."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shutil
import struct
import subprocess
import tempfile
import numpy as np
from uniform_events import context
from recast_lesion import DEST,FIRST,GRAPHS,base,read,prepare,first

OUT=DEST/'pregoro_loop'


def remove_pair(blob,ids):
    if blob[:8]!=b'OLORN001' or len(set(ids))!=2:
        raise ValueError('invalid channel file or pair')
    offset=44
    for _ in range(5):
        offset+=4+4*struct.unpack_from('<I',blob,offset)[0]
    group=struct.unpack_from('<30I',blob,offset)
    if group[0]!=29 or len(set(group[1:]))!=29 or not set(ids)<=set(group[1:]):
        raise ValueError('unexpected forward population')
    remaining=[i for i in group[1:] if i not in ids]
    return blob[:offset]+struct.pack('<28I',27,*remaining)+blob[offset+120:]


def run(exe,root,row,ids):
    s,l,g,k=row['tag']
    tag=f'{s}-{l}-{g}'
    folder=root/f'{tag}-{k}'
    shutil.copytree(root/f'seed{s}',folder)
    graph=GRAPHS/f'{tag}.olb'
    assert base.digest(graph)==row['graph']
    shutil.copyfile(graph,folder/'brain.olb')
    channel=folder/'brain.orn'
    channel.write_bytes(remove_pair(channel.read_bytes(),ids))
    path=OUT/(folder.name+'.npz')
    if path.exists():
        with np.load(path) as z:
            assert str(z['graph'])==row['graph'] and str(z['channel'])==base.digest(channel)
            x=z['trace']
    else:
        raw=subprocess.check_output([exe,folder,str(k*base.d.GRADIENT),'0'])
        x=np.frombuffer(raw,np.float64).reshape(20000,53)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
    ref=read(row['tag'])
    t=first((x[:,:39]!=ref[:,:39]).any(1))
    limit=20000 if t is None else t+1
    np.testing.assert_array_equal(x[:limit,[46,47,48,50,51,52]],ref[:limit,[46,47,48,50,51,52]])
    assert (x[:limit,49]<=ref[:limit,49]).all()
    cells=DEST/f'cells-{tag}-high.npz'
    if row['original']['first5']==1:
        with np.load(cells) as z:
            mask=np.isin(z['ids'],ids)
            assert mask.sum()==2
            expected=z['counts'][:,~mask].sum(1)
        n=min(limit,len(expected))
        np.testing.assert_array_equal(x[:n,49],expected[:n])
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as tmp:
            np.savez_compressed(tmp,trace=x,graph=row['graph'],channel=base.digest(channel))
        Path(tmp.name).replace(path)
    print(folder.name,t,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    panel=json.loads((DEST/'panel.json').read_text())
    ctx=context()
    ids=[ctx.state['base'].index[k] for k in ('3620633','3946166')]
    assert len(panel)==48
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=base.build(root,counter=True,thin=True,driver='odor_onset')
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda r:run(exe,root,r,ids),panel))
