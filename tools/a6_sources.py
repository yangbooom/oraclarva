"""Reconstruct observed pre-reset A6 potentials without changing spike history."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from scipy.signal import lfilter
from pregoro_pairs import build,OUT,DEST,base,read,first

NAMES=['descending','start','recovery','pair1','posterior','sez','external']


def decompose(counts,spikes,external):
    n=len(counts)
    impulse=np.zeros((n,7))
    impulse[:,0]=counts*.15
    impulse[1:,1]=spikes[:-1,0]*1.8
    impulse[600:,2]=spikes[:-600,1]*1.8
    impulse[1:,3:6]=-4.*spikes[:-1,2:5]
    for col in range(6):
        d=np.exp(-.2 if col<3 else -.1)
        impulse[:,col]=lfilter([d],[1,-d],impulse[:,col])
    impulse[:,6]=external*1e9
    result=np.zeros_like(impulse)
    start=0
    for end in [*np.flatnonzero(spikes[:,5]),n-1]:
        if start<=end:
            result[start:end+1]=lfilter([5.],[1,-.95],impulse[start:end+1],axis=0)
        start=end+3
    return result


def check(folder):
    lines=(folder/'axial').read_text().splitlines()
    inputs={tuple(x.split()[1:]) for x in lines if x.startswith('synapse ') and x.split()[2]=='18'}
    assert inputs=={(str(i),'18','1.8e-09' if i in (0,10) else '4e-09',
                     'excitatory' if i in (0,10) else 'inhibitory','600' if i==10 else '0')
                    for i in (0,10,3,24,43)}
    assert (folder/'axial.bridge').read_text().splitlines()[1]=='18 1.5e-10'


def observe(exe,r):
    tag=r['tag']
    stem='-'.join(map(str,tag))
    folder=base.ROOT/f'data/local/research98/seed{tag[0]}'
    check(folder)
    with np.load(OUT/f'{stem}.npz') as z:
        pair=[read(tag),z['trace']]
    change=first(pair[0][:,44]!=pair[1][:,44])
    result=dict(tag=tag,change=change)
    for label,x in zip(('original','cut'),pair):
        raw=subprocess.check_output([exe,folder],input=x.tobytes())
        y=np.frombuffer(raw,dtype=[('spikes','u1',6),('peak','<f8'),('external','<f8')])
        spikes=y['spikes']
        np.testing.assert_array_equal(spikes[:,5],x[:,44])
        v=decompose(x[:,49],spikes,y['external'])
        active=np.ones(len(y),bool)
        for lag in (1,2):
            active[lag:] &= ~spikes[:-lag,5].astype(bool)
        error=float(abs(v.sum(1)[active]-(y['peak'][active]*1000+65)).max())
        if error>1e-9:
            raise ValueError(error)
        np.testing.assert_array_equal(v.sum(1)>=15,x[:,44])
        events=np.flatnonzero(x[:,44])
        result[label]=dict(error=error,events=events.tolist(),mv=v[events].tolist(),
            recovery=np.flatnonzero(spikes[:,1]).tolist(),at_change=None if change is None else v[change].tolist())
        np.savez_compressed(OUT/f'sources_{stem}_{label}.npz',spikes=spikes,mv=v)
    return result


if __name__=='__main__':
    rows=json.loads((OUT/'scores.json').read_text())['rows']
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),sources=True)
        with ThreadPoolExecutor(4) as pool:
            results=list(pool.map(lambda r:observe(exe,r),rows))
    (OUT/'sources.json').write_text(json.dumps(dict(columns=NAMES,rows=results),indent=2))
    for s in (1,5):
        r=next(r for r in results if r['tag'][0]==s)
        print(s,r['change'],[(k,r[k]['at_change'],r[k]['recovery']) for k in ('original','cut')])
