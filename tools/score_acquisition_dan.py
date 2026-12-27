"""Compare complete panels only, retaining each host's training event stream."""
from acquisition_cross import OUT, np


def residual(base, hybrid, av):
    if base.shape != hybrid.shape or base.shape[:4] != (6,6,2,2):
        raise ValueError("incomplete panel")
    idx = np.arange(6)
    np.testing.assert_array_equal(base[idx,idx], hybrid[idx,idx])
    def contrast(x):
        return (x[:,:,:,0] - x[:,:,:,1])[...,av]
    full = contrast(base)
    def error(x):
        return ((x-full)**2).sum(axis=(0,1,3,4))
    denom = error(full[idx,idx])
    if not np.all(denom > 0):
        raise ValueError("no baseline variation")
    return error(contrast(hybrid))/denom


if __name__ == '__main__':
    base = np.stack([np.load(OUT/f'{i}.npz')['weights'] for i in range(6)])
    av = np.load(OUT/'0.npz')['av']
    for group in ('dan','dan_mb','dan_other'):
        panel = np.stack([np.load(OUT/f'{group}_host{s}.npy') for s in range(6)], axis=1)
        print(group, residual(base, panel, av))
