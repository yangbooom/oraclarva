"""Paired sugar-minus-omission drive by presynaptic cell and polarity."""
import numpy as np


def paired(counts, weights):
    if counts.shape != (6,2,3,3,2,len(weights)) or np.any(counts<0):
        raise ValueError('incomplete arrival panel')
    out = np.empty((2,2,len(weights)))
    for order, odor in np.ndindex(2,2):
        window = order ^ odor
        x = counts[:,order,:,:,window].astype(float)
        out[order,odor] = (x[:,odor+1]-x[:,0]).mean((0,1))*weights
    return out


if __name__ == '__main__':
    from acquisition_cross import OUT, ORDERS
    assert tuple(ORDERS)==('AB','BA')
    effects, total = [], []
    for s in range(6):
        with np.load(OUT/f'arrivals{s}.npz') as z:
            if not s:
                ids = z['ids']
            np.testing.assert_array_equal(z['ids'],ids)
            w = z['weights']
            x = paired(z['counts'],w)
            effects.append(x)
            total.append(np.stack([x[...,w>0].sum(-1),-x[...,w<0].sum(-1)],-1))
    total = np.array(total)
    effects = np.array(effects)
    ref = [0,1,3,5]
    print('means E,I',total.mean((1,2)).round(1))
    for s in (2,4):
        gap = (total[ref].mean(0)-total[s])*[1,-1]
        diff = effects[ref].mean(0)-effects[s]
        np.testing.assert_allclose(diff.sum(-1),gap.sum(-1))
        print(s,'gap',gap.round(1).tolist())
        for j in np.argsort(-abs(diff.mean((0,1))))[:5]:
            print(ids[j],diff[...,j].round(1).tolist())
