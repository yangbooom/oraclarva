"""Paired SEZ, MDN and Pair1 spike counts around a common first physical sweep."""
from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from recast_lesion import DEST,FIRST,base,read,first


def observe(exe,row):
    s,l,g,k=row['tag']
    t=row['original']['ms5']-1
    root=base.ROOT/f'data/local/research98/seed{s}'
    result=dict(tag=row['tag'],tick=t,recovered=row['original']['center']==1)
    for arm,sign in [('low',k),('high',-k),('uniform',0)]:
        if sign:
            x=read((s,l,g,sign))
        else:
            with np.load(FIRST.parent/f'uniform_order98/{s}_{l}_{g}.npz') as z:
                ref=z['trace']
            with np.load(FIRST.parent/f'hjk_replay98/{s}-{l}-{g}-0.npz') as z:
                x=np.column_stack((ref,z['original']))
        raw=subprocess.check_output([exe,root],input=x.tobytes())
        events=np.frombuffer(raw,np.uint8).reshape(20000,5)
        np.testing.assert_array_equal(events[:,3:],x[:,43:45])
        np.savez_compressed(DEST/f'axial-{s}-{l}-{g}-{sign}.npz',spikes=events)
        assert 999<=t<19000
        side=np.argmax(x[:t+1,51:].sum(0))
        result[arm]=dict(before=events[t-999:t+1].sum(0).tolist(),after=events[t+1:t+1001].sum(0).tolist(),
                         a5=first(events[t+1:t+5001,3]),opposite=first(x[t+1:t+5001,52-side]))
    return result


if __name__=='__main__':
    rows=[r for r in json.loads((DEST/'panel.json').read_text()) if r['original']['first5']==-1]
    with tempfile.TemporaryDirectory() as tmp:
        exe=base.build(Path(tmp),driver='recast_axial')
        data=[observe(exe,r) for r in rows]
    (DEST/'axial.json').write_text(json.dumps(data,indent=2))
    for flag in (True,False):
        for label in ('low','high','uniform'):
            group=[r[label] for r in data if r['recovered']==flag]
            print(flag,label,*[np.sum([x[k] for x in group],axis=0) for k in ('before','after')])
