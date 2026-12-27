"""Recompute all contrasts by explicit arm indices, including omission controls."""
from balanced_valence import np,DEST,ARMS,NAMES,json,score


def main():
    data=[]
    for s in range(6):
        with np.load(DEST/f'{s}.npz') as z:
            np.testing.assert_array_equal(z['arms'],ARMS)
            np.testing.assert_array_equal(z['names'],NAMES)
            assert np.isfinite(z['weights']).all()
            data.append(z['values'])
    y=np.stack(data)
    d=score(y)
    vs_omit=np.empty_like(d)
    for s,j,a in np.ndindex(6,2,2):
        sign=1 if j==0 else -1
        own=1+2*j+a
        other=1+2*j+(1-a)
        def effect(g):
            return (y[s,:,g,a]-y[s,:,g,2]).mean(0)
        np.testing.assert_allclose(d[s,j,a],sign*(effect(own)-effect(other)),atol=1e-12)
        vs_omit[s,j,a]=sign*(effect(own)-effect(0))
    for name,arr in [('reciprocal',d),('omission',vs_omit)]:
        for k in range(3):
            v=arr[...,k]
            print(name,NAMES[k],v.mean(0).round(3).tolist(),(v>0).all(2).sum(0),(v>0).all((1,2)).sum())
    (DEST/'aligned.json').write_text(json.dumps(d.tolist()))


if __name__=='__main__':
    main()
