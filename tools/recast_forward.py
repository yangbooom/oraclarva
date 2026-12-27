"""Separate dVNC excitation from PDM-driven SEZ inhibition on high-first paths."""
from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from recast_lesion import DEST,FIRST,base,read,first


def split(x):
    a,b,c,d=x
    return np.stack(((b-a+d-c)/2,(c-a+d-b)/2,d-b-c+a))


def run(exe,r):
    s,l,g,neg=r['tag']
    x=read((s,l,g,-neg))
    with np.load(FIRST.parent/f'hjk_replay98/{s}-{l}-{g}-0.npz') as z:
        blank=z['original'][:,3:5]
    t=r['tick']+1
    start=first((blank!=x[:,49:51]).any(1))
    assert start is not None and start<t+1000
    data=np.column_stack((x,blank))[:t+1000]
    raw=subprocess.check_output([exe,base.ROOT/f'data/local/research98/seed{s}',str(start),str(len(data))],input=data.tobytes())
    a=np.frombuffer(raw,np.uint8).reshape(-1,3)
    y=np.concatenate((np.repeat(a[:start,None,:],4,axis=1),a[start:].reshape(-1,4,3)))
    with np.load(DEST/f'axial-{s}-{l}-{g}-{-neg}.npz') as z:
        np.testing.assert_array_equal(y[:,3],z['spikes'][:len(data),[0,3,4]])
    counts=y[t:].sum(0).astype(int)
    return dict(tag=r['tag'],start=start,counts=counts.tolist(),effects=split(counts).tolist())


if __name__=='__main__':
    panel=json.loads((DEST/'axial.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        exe=base.build(Path(tmp),driver='recast_forward')
        rows=[run(exe,r) for r in panel]
    for key in ('counts','effects'):
        print(key,np.sum([r[key] for r in rows],axis=0))
    (DEST/'forward.json').write_text(json.dumps(rows,indent=2))
