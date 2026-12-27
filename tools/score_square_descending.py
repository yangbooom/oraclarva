"""First delivered channel difference versus first axial and cast output difference."""
import numpy as np


def first(x):
    ticks=np.flatnonzero(x)
    return int(ticks[0]) if ticks.size else len(x)


def differences(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=7:
        raise ValueError('expected five inputs, A5 and cast')
    diff=a!=b
    return [first(diff[:,:2].any(1)),*[first(col) for col in diff[:,2:].T]]


def summarize(x):
    n=11000
    a=x[x[:,4]<n]
    leading=a[:,:4].min(1)
    assert (leading<=a[:,4]).all()
    print('A5',len(a),'prior/onset by LR MDN F PDM', (a[:,:4]<=a[:,4,None]).sum(0),
          'unique earliest', ((a[:,:4]==leading[:,None]) &
          ((a[:,:4]==leading[:,None]).sum(1)==1)[:,None]).sum(0),
          'cast earlier', (a[:,5]<a[:,4]).sum(),
          'pre-odor A5', (a[:,4]<1000).sum())
    print('forward only at A5', ((a[:,2]<=a[:,4]) &
          (a[:,[0,1,3]]>a[:,4,None]).all(1)).sum(),
          'no forward yet', (a[:,2]>a[:,4]).sum(),
          'first A5 quartiles',np.percentile(a[:,4],[25,50,75]))


def main():
    from square_body import OUT
    rows=np.empty((2,6,2,2,2,3,11000,7),dtype=np.int32)
    for g,s,i,m,b,h in np.ndindex(*rows.shape[:-2]):
        name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
        with np.load(OUT/name) as z,np.load(OUT/'descending'/name) as d:
            assert z['graph']==d['graph']
            rows[g,s,i,m,b,h]=np.column_stack((d['events'],z['trace'][:,[43,45]]))
    for group in rows:
        stim=np.array([differences(r[h],r[2]) for r in group.reshape(-1,3,11000,7)
                       for h in range(2)])
        assert (stim>=1000).all()
        print('odor vs blank')
        summarize(stim)
        for h in (0,1,2):
            pair=np.array([differences(r[0,h],r[1,h]) for r in group.reshape(-1,2,3,11000,7)])
            print('reciprocal',h)
            if (pair[:,4]<11000).any():
                summarize(pair)
            else:
                print('no A5 difference')
    np.save(OUT/'delivered.npy',rows.astype(np.int16))


if __name__=='__main__':
    main()
