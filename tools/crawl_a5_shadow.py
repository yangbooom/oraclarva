"""One-cell A5 current reconstruction with archived presynaptic events fixed."""
import math
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'data/local'
base=root/'l1em_public_connectome/runs/control/mujoco_v1'

def shadow(e,drop=()):
    assert not e[:,[2,3,25]].any()
    exc=inh=0.
    v=-.065
    refractory=0
    spikes=[]
    values=[]
    qe,qi=math.exp(-.2),math.exp(-.1)
    for t in range(len(e)):
        if t>=570 and e[t-570,9]:
            exc+=1.8e-9
        exc*=qe
        inh*=qi
        if refractory:
            refractory-=1
            v=-.065
        else:
            v+=.001*((-.065-v)+1e8*(exc-inh))/.02
        if 74840<=t<75000:
            values.append((t,v*1e3,inh*1e9))
        if v>=-.050:
            spikes.append(t)
            v=-.065
            refractory=2
        if e[t,23]:
            inh+=4e-9
        if e[t,43] and drop is not None and t not in drop:
            inh+=4e-9
    return np.array(spikes),np.array(values)

for s in range(6):
    graph=(root/f'research98/seed{s}/axial').read_text().splitlines()
    assert {r for r in graph if r.startswith('synapse ') and r.split()[2]=='17'}=={
        'synapse 9 17 1.8e-09 excitatory 570',*(f'synapse {i} 17 4e-09 inhibitory 0' for i in (3,23,43))}
    with np.load(base/f'relay_crawl98/seed{s}.npz') as z:
        e=z['events']
    ref=np.flatnonzero(e[:,17])
    with np.load(base/f'crawl_v98/seed{s}.npz') as z:
        np.testing.assert_array_equal(ref,z['spikes_A5'])
    baseline,_=shadow(e)
    np.testing.assert_array_equal(baseline,ref)
    off,_=shadow(e,None)
    expected=np.flatnonzero(e[:,9])+572
    expected=expected[expected<len(e)]
    np.testing.assert_array_equal(off,expected)
    idx=np.searchsorted(expected,ref,side='right')-1
    assert min(idx)>=0 and len(set(idx))==len(ref)
    print(s,len(ref),len(off),'missing',len(off)-len(ref),'delays',(ref-expected[idx])[ref!=expected[idx]])
    if s==1:
        for drop in ((),(74847,),(74855,),(74847,74855),None):
            spikes,v=shadow(e,drop)
            if drop is not None:
                target=np.sort(np.append(ref,74895)) if len(drop)==2 else ref
                np.testing.assert_array_equal(spikes,target)
            w=v[v[:,0]>=74893]
            print(drop,'spikes',spikes[(spikes>74800)&(spikes<75000)],'new',np.setdiff1d(spikes,ref),
                  'start',v[v[:,0]==74892],w[0],w[2],'max',w[w[:,1].argmax()])
