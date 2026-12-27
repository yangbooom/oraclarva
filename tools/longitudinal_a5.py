"""Reconstruct A5 membrane terms under recorded resets, without altering dynamics."""
from scipy.signal import lfilter
from longitudinal_restart import DEST,np,json,host

LABELS=('sensor','sez','pair_syn','posterior','pair_gate')


def inputs(y):
    n=len(y)
    currents=np.zeros((n,5))
    currents[570:,0]=y[:-570,1]*1.8
    currents[1:,1:4]=-4.*y[:-1,3:6]
    for j in range(4):
        d=np.exp(-.2 if j==0 else -.1)
        currents[:,j]=lfilter([d],[1,-d],currents[:,j])
    last=np.maximum.accumulate(np.where(y[:,4],np.arange(n),-1))
    t=np.arange(1,n)
    currents[1:,4]=np.where(last[:-1]>=0,-4.*np.exp(-(t-last[:-1])/2000),0.)
    return currents


def voltage(y):
    currents=inputs(y)
    n=len(y)
    v=np.zeros_like(currents)
    start=0
    for end in [*np.flatnonzero(y[:,2]),n-1]:
        if start<=end:
            v[start:end+1]=lfilter([5.],[1,-.95],currents[start:end+1],axis=0)
        start=end+3
    np.testing.assert_array_equal(v.sum(1)>=15,y[:,2])
    return v


def main():
    rows=json.loads((DEST/'restart.json').read_text())
    assert len(rows)==72
    for r in rows:
        s,o,a,k=(r[j] for j in ('seed','order','arm','sign'))
        folder=host.ROOT/f'data/local/research98/seed{s}'
        assert (folder/'axial.bridge').read_text().splitlines()[4]=='3 2.0 4e-09'
        syn=[line.split() for line in (folder/'axial').read_text().splitlines() if line.startswith('synapse ') and line.split()[2]=='17']
        assert {(int(z[1]),float(z[3]),z[4],int(z[5])) for z in syn}=={(9,1.8e-9,'excitatory',570),
            *((i,4e-9,'inhibitory',0) for i in (3,23,43))}
        with np.load(DEST/f'axial-{s}-{o}-{a}-{k}.npz') as z:
            y=z['events']
        v=voltage(y)
        if r['status']!='missing':
            continue
        for offset in r['arrivals']:
            t=r['t']+offset
            w=v[t:min(t+100,r['t']+5001)]
            peak=w.sum(1).argmax()
            r['terms']=w[peak].tolist()
            r['peak']=float(w[peak].sum())
            r['single_terms']=[LABELS[i] for i in range(1,5) if (w.sum(1)-w[:,i]).max()>=15]
            print(s,o,a,k,round(r['peak'],2),np.round(w[peak],2),r['single_terms'])
    (DEST/'a5_terms.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
