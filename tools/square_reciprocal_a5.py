"""Locate first divergence in reciprocal A+/B+ tests, retaining blank trials."""
from square_a5 import np,replay,transfer
from collections import Counter


def drivers(a,b):
    hits=np.flatnonzero(a[:,17]!=b[:,17])
    if not len(hits):
        return 'same',len(a)
    end=int(hits[0])+1
    assert np.array_equal(a[:end,23],b[:end,23])
    assert not a[:,3].any() and not b[:,3].any()
    for x,y in ((a,b),(b,a)):
        assert transfer(x,y,[9,43],end)
    label=tuple(j for j in (9,43) if transfer(a,b,j,end) and transfer(b,a,j,end))
    return str(label),end-1


def main():
    from square_body import OUT
    for g in range(2):
        counts=Counter()
        for s,i,m in np.ndindex(6,2,2):
            for h in range(3):
                pair=[]
                for b in range(2):
                    with np.load(OUT/'axial'/f'{g}-{s}-{i}-{2*m+b}-{h}.npz') as z:
                        pair.append(z['events'])
                label,t=drivers(*pair)
                counts['blank' if h==2 else 'odor',label,t<1000]+=1
        print(g,counts)


if __name__=='__main__':
    main()
