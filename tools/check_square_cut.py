"""Independent reciprocal score from per-trial files, averaging order last."""
from square_body import OUT, np
from score_square_body import measure


def reciprocal(x):
    # timing, circuit, order, contingency, trained, test, readout
    result=np.zeros((6,2,2,x.shape[-1]))
    for s,m,h in np.ndindex(6,2,2):
        for g,i,b in np.ndindex(2,2,2):
            v=x[g,s,i,m,b]
            sign=(-1)**(m+g+int(b!=h))
            result[s,m,h]+=sign*(v[h]-v[2])/2
    return result


def main():
    raw=np.load(OUT/'cut722.npz')['counts']
    metrics=np.empty((2,*raw.shape[:6],5))
    for g,s,i,m,b in np.ndindex(2,6,2,2,2):
        for arm,base in enumerate((OUT,OUT/'cut722_body')):
            for h in range(3):
                key=g,s,i,m,b,h
                with np.load(base/f'{g}-{s}-{i}-{2*m+b}-{h}.npz') as z:
                    if h==0: ref=str(z['prefix']),str(z['graph'])
                    assert ref==(str(z['prefix']),str(z['graph']))
                    np.testing.assert_array_equal(z['counts'],raw[key][arm])
                    metrics[(arm,*key)]=measure(z['trace'])
    for arm,base in enumerate((OUT,OUT/'cut722_body')):
        np.testing.assert_array_equal(np.load(base/'metrics.npy'),metrics[arm])
        y=reciprocal(metrics[arm])[...,[3,0]]
        print('cut',arm,'absolute',abs(y).sum((0,2)).round(3),'mean',y.mean((0,2)).round(3),
              'positive',(y>0).sum((0,2)))
        print('joint',(y>0).all((1,2)).sum(0))


if __name__=='__main__':
    main()
