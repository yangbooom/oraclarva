"""Counterbalance the middle training cycle without changing reinforcement count."""
from balanced_valence import DEST,ORDERS,np,run,score,os


def main():
    values=[]
    for s in range(6):
        path=DEST/'alternate'/f'{s}.npz'
        if not path.exists():
            run(s,alternate=True)
        with np.load(path) as z,np.load(DEST/f'{s}.npz') as ref:
            np.testing.assert_array_equal(z['orders'],[[o,o[::-1],o] for o in ORDERS])
            for k in ('initial','arms','names'):
                np.testing.assert_array_equal(z[k],ref[k])
            values.append(z['values'])
    d=score(np.stack(values))
    for k in range(3):
        x=d[...,k]*(-1 if k==2 else 1)
        print(k,x.mean(0),(x>0).all(2).sum(0),(x>0).all((1,2)).sum())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    main()
