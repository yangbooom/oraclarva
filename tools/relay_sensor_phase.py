"""Audit actual sensory origin and adaptation in archived anterior wave links."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from audit_first_heading import ROOT

DEST=ROOT/'relay_crawl98'


def ceiling(t):
    # Closed form of the maximal sensory voltage after one reset, in mV.
    q,d=.95,np.exp(-1/4000)
    start=int(np.floor(4000*np.log(3.35)))+1
    n=t-start+1
    return 0. if n<=0 else 20*((1-q**n)/(1-q)-3.35*d**start*(d**n-q**n)/(d-q))


def read(seed):
    folder=Path(__file__).resolve().parents[1]/f'data/local/research98/seed{seed}'
    fixture=(folder/'axial').read_text().splitlines()
    assert not any(line.startswith('synapse ') and int(line.split()[2]) in (5,6,7,8) for line in fixture)
    cfg={k:float(v) for _,k,v in (r.split() for r in fixture if r.startswith('config '))}
    assert [cfg[k] for k in ('dt_s','tau_m_s','resistance_ohm','v_reset_v','v_rest_v','v_threshold_v')]==[.001,.02,1e8,-.065,-.065,-.05]
    parms=(folder/'axial.feedback').read_text().splitlines()
    assert list(map(int,parms[2].split()))==list(range(4,12))
    maximum,tau,fraction=map(float,parms[4].split()[3:6])
    assert (maximum,tau,fraction)==(4e-9,4.,3.35)
    with np.load(DEST/f'seed{seed}.npz') as z:
        y=z['events']
        assert y.shape==(120000,44) and not y[:,25].any()
        for j in range(1,7):
            np.testing.assert_array_equal(np.flatnonzero(y[:,12+j]),z[f'spikes_A{j}'])
    result=[]
    for i in (5,4,3,2):
        source,target,sensor=[np.flatnonzero(y[:,k]) for k in (12+i,11+i,3+i)]
        np.testing.assert_array_equal(target,(sensor+572)[sensor+572<len(y)])
        for t in source.tolist():
            if t+900>=len(y):
                continue
            b=target[target>t]
            lag=int(b[0]-t) if b.size else None
            last=sensor[sensor<t]
            age=int(t-last[-1]) if len(last) else None
            ratio=0. if age is None else fraction*np.exp(-age/(1000*tau))
            blocked=bool(ratio*np.exp(-328/(1000*tau))>=1)
            state='late' if lag is None or lag>900 else ('early' if lag<300 else 'ok')
            limited=age is not None and age+328<5008
            result.append(dict(limited=limited,seed=seed,start=t,segment=i,lag=lag,age=age,ratio=ratio,
                               blocked=blocked,prior=lag is not None and lag<572,state=state,
                               interval=(lag-572+age if age is not None and lag is not None else None)))
    return result


if __name__=='__main__':
    rows=[r for s in range(6) for r in read(s)]
    assert ceiling(5007)<15<=ceiling(5008)
    print('bound mV',ceiling(5007),ceiling(5008))
    print(Counter((r['state'],r['prior'],r['limited']) for r in rows))
    for key in ('segment','seed'):
        print(Counter((r[key],r['state']) for r in rows))
    print(Counter((r['state'],r['prior'],r['blocked']) for r in rows))
    print('late intervals',[(r['seed'],r['segment'],r['age'],r['lag'],r['interval']) for r in rows if r['state']=='late'])
    print('excluded prior',Counter(r['state'] for r in rows if r['prior']))
    (DEST/'sensor_phase.json').write_text(json.dumps(rows,indent=2))
