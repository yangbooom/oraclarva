"""DAN covariance shares of the sign main effect, separately by order."""
import numpy as np


def shares(x):
    # circuit, order, DAN, KC, MBON
    if x.ndim != 5 or not np.isfinite(x).all():
        raise ValueError('invalid credit panel')
    z = x-x.mean(0)
    total = z.sum(2)
    norm = (total**2).sum((0,2,3))
    if np.any(norm == 0):
        raise ValueError('no circuit effect')
    out = (z*total[:,:,None]).sum((0,3,4))/norm[:,None]
    np.testing.assert_allclose(out.sum(1),1)
    return out


if __name__ == '__main__':
    from acquisition_cross import OUT
    data, gates = [], []
    for s in range(6):
        with np.load(OUT/f'gate{s}.npz') as z:
            if not s:
                ids, eligible = z['ids'], z['eligible']
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(eligible,z['eligible'])
            c = z['credits']
            data.append((c[:,:,0]-c[:,:,1]).mean(0))
            gates.append(z['gates'])
    x = np.stack(data)
    g = np.stack(gates)
    q = shares(x)
    loo = np.stack([shares(np.delete(x,s,axis=0)) for s in range(6)])
    for j in np.flatnonzero(eligible):
        h = g[...,j]
        print(ids[j], 'open, overlap', (h[...,1]>0).sum(), (h[...,2]>8).sum(),
              'shares', q[:,j].round(4), 'loo', loo[:,:,j].min(0).round(4),
              loo[:,:,j].max(0).round(4),'ticks/arm', h[...,1].sum(-1).mean((1,2)).round(1).tolist())
