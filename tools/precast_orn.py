"""Instrument private copies of the native indexed odor loop through first cast."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import check_native_research as host
from observe_bilateral import prepare
from indexed_signal import FIRST, SECOND, GRAPHS, base

DEST=FIRST.parent/'hjk_precast98'


def build(root):
    native=root/'native'
    native.mkdir()
    for pattern in ('*.hpp','*.cpp','*.h','*.inc'):
        for path in (host.ROOT/'native').glob(pattern):
            shutil.copyfile(path,native/path.name)
    path=native/'mobile_brain.cpp'
    src='extern int arm, receptor[65536]; extern unsigned char events[3][10][6][3];\n'+path.read_text()
    for j,(statement,idx) in enumerate([('g_[item.neuron] += 68.75;', 'item.neuron'),
                                        ('g_[i] += bg_weight_;','i'), ('fired_.push_back(i);','i')]):
        if statement not in src:
            raise ValueError(statement)
        src=src.replace(statement,'{ '+statement+f' if(receptor[{idx}]) ++events[arm][t][receptor[{idx}]-1][{j}]; }}',1)
    path.write_text(src)
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver='precast_orn',counter=True,thin=True)
    finally:
        host.ROOT=prev


def run(seed):
    work=root/f'seed{seed}'
    for slot,source in enumerate((FIRST,SECOND),1):
        paired=source/'intact/paired'
        trials=json.loads((paired/f'{seed}.json').read_text())['trials']
        for group in ('A+','B+'):
            tag=f'{seed}-{slot}-{group}'
            graph=GRAPHS/f'{tag}.olb'
            subset=[r for r in trials if r['group']==group and r['odor']=='B']
            assert sorted(r['sign'] for r in subset)==[-1,1]
            assert all(r['graph']==base.digest(graph) and r['channels']==base.digest(work/'brain.orn') for r in subset)
            shutil.copyfile(graph,work/'brain.olb')
            timing=[]
            for sign in (0,-1,1):
                with np.load(DEST.parent/'hjk_replay98'/f'{tag}-{sign}.npz') as z:
                    timing.append(z['original'])
            cast=np.flatnonzero(timing[0][:,5:].any(1))
            n=int(cast[0])+1 if cast.size else 20000
            raw=subprocess.check_output([exe,work,str(n)])
            ids=np.frombuffer(raw,'<u4',6)
            rows=np.frombuffer(raw[24:],dtype=[('x','<f8',69),('events','u1',(10,6,3))])
            x=rows['x']
            assert len(x)==n and np.isfinite(x).all()
            for delivered in timing:
                np.testing.assert_array_equal(x[:,46:53],delivered[:n])
            for sign in (-1,1):
                with np.load(paired/f'seed{seed}'/f'{group}B_{sign}.npz') as z:
                    np.testing.assert_array_equal(x[:,:46],z['trace'][:n,:46])
            sensory=x[:,53:].reshape(n,2,8)
            np.savez_compressed(DEST/f'{tag}.npz',ids=ids,sensory=sensory,events=rows['events'])
            print(tag,n,rows['events'].sum((0,1,2)),flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=build(root)
        prepare(root)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run,[0,5,1,4,2,3]))
    sensory=[]
    totals=[]
    for seed in range(6):
        for slot in (1,2):
            for group in ('A+','B+'):
                with np.load(DEST/f'{seed}-{slot}-{group}.npz') as z:
                    sensory.append(z['sensory'])
                    totals.append(z['events'].sum((0,1,2)))
    c=np.concatenate(sensory)
    print('total ms, no cast or last tick',len(c),sum(len(x)==20000 for x in sensory))
    print('initial concentration',c[0,:,:2],'max change',
          max(abs(x[:,:,:2]-x[:1,:,:2]).max() for x in sensory))
    print('drive range',c[:,:,[3,6]].min(),c[:,:,[3,6]].max(),
          'retention min',c[:,:,[4,7]].min())
    print('added, background, ORN spikes',np.sum(totals,axis=0))
