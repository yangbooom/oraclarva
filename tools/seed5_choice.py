"""Locate absent seed-5 turns with archived uniform voltages and delayed B onset."""
import json
import numpy as np
from scipy.signal import lfilter

from audit_first_heading import ROOT,classify
from score_pregoro import trains


def voltage(s,l,g):
    with np.load(ROOT/f'cast_voltage98/{s}.npz') as z:
        v=z['values'][z['keys'].tolist().index([str(l),g,'blank','A'])]
    with np.load(ROOT/f'hjk_replay98/{s}-{l}-{g}-0.npz') as z:
        dn=z['original']
    np.testing.assert_array_equal(v[:,:,3],dn[:4000,5:7])
    gate=lfilter([1],[1,-np.exp(-.002)],dn[:4000,4])
    np.testing.assert_allclose(v[:,0,4],gate,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(v[:,1,4],v[:,0,4])
    contribution=lfilter([.04],[1,-.95],gate)
    return v,contribution,dn


def assess(l,g):
    v,p,dn=voltage(5,l,g)
    assert not v[:,:,[1,3,5]].any()
    t,j=map(int,np.unravel_index(np.argmax(v[:,:,0]),(4000,2)))
    with np.load(ROOT/f'uniform_order98/5_{l}_{g}.npz') as z:
        u=z['trace']
    with np.load(ROOT/'naive_cast98/5.npz') as z:
        e=z['events'][z['keys'].tolist().index([str(l),g,'A','0'])]
    assert not e.any() and not u[:,45].any()
    onset=[]
    windows=[]
    for k in (-1,1):
        folder=ROOT/('indexed_memory98' if l==1 else 'indexed_second98')/'intact/paired/seed5'
        for o in 'AB':
            with np.load(folder/f'{g}{o}_{k}.npz') as z:
                np.testing.assert_array_equal(z['trace'],u)
        with np.load(ROOT/f'odor_onset98/5-{l}-{g}-{k}.npz') as z:
            x=z['trace']
        np.testing.assert_array_equal(x[:1000,:46],u[:1000])
        h=classify(x[:,:46],k)
        # Difference of two pre-first-spike voltages under the same local noise.
        delta=lfilter([.04],[1,-.95],lfilter([1],[1,-np.exp(-.002)],x[:,50]-dn[:,4]))
        if h['cast_tick'] is not None:
            assert x[h['cast_tick'],51]==1
        windows.append(delta[10240:10244].tolist())
        onset.append([k,h['cast_tick'],h['ms5'],int(x[:,45].sum()),int(x[:,50].sum())])
    compare=[]
    for s in range(5):
        w,q,ref=voltage(s,l,g)
        hits=np.argwhere(w[:,:,3])
        if not hits.size:
            continue
        i,side=map(int,hits[0])
        assert not w[:i+1,:,1].any() and not w[:i,:,5].any()
        diff=(w[i,side,0]-v[i,side,0])*1000
        pdm=q[i]-p[i]
        compare.append([s,i,side,float(diff),float(pdm),float(diff-pdm)])
    return dict(slot=l,group=g,gate_delta=windows,turns=onset,counts=dn.sum(0).tolist(),waves=len(trains(u)),
                peak_tick=t,side=j,gap_mV=float((v[t,j,2]-v[t,j,0])*1000),
                gate_mV=float(p[t]),compare=compare)


if __name__=='__main__':
    rows=[assess(l,g) for l in (1,2) for g in ('A+','B+')]
    with np.load(ROOT/'hjk_replay98/5-1-A+-0.npz') as z:
        baseline=z['original'][:,4]
    for r in rows:
        with np.load(ROOT/f"hjk_replay98/5-{r['slot']}-{r['group']}-0.npz") as z:
            np.testing.assert_array_equal(baseline[:10244],z['original'][:10244,4])
    bounds=[]
    for t in range(10240,10244):
        below=[0.]
        above=[]
        for r in rows:
            for trial,delta in zip(r['turns'],r['gate_delta'],strict=True):
                tick=trial[1]
                if tick is None or tick>t:
                    below.append(delta[t-10240])
                elif tick==t:
                    above.append(delta[t-10240])
        assert max(below)<min(above)
        bounds.append([t,max(below),min(above)])
    print(bounds)
    (ROOT/'seed5_choice98.json').write_text(json.dumps(dict(rows=rows,bounds=bounds),indent=2))
