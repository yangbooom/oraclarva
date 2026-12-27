"""Anatomical partition from TRACK_D, independent of response direction."""
from square_cancellation import contrasts,stable,np
from square_body import OUT

GROUPS={
    'ipsilateral':[358,586,671,756,856,1039,1041,1727,2285,2319,2508,2765,2797,2876],
    'contralateral':[229,230,234,326,730,795,996,1377,1379,1415,2062,2345,3003],
    'bilateral':[731,794],
}


def main():
    with np.load(OUT/'key_cells.npz') as z:
        f=z['forward']
        np.testing.assert_array_equal(sorted(sum(GROUPS.values(),[])),sorted(f))
        c=z['counts']
    x=contrasts(np.stack([c[...,v].sum(-1) for v in GROUPS.values()],axis=-1))
    np.testing.assert_array_equal(x.sum(-1),contrasts(c[...,f]).sum(-1))
    for direction in (1,-1):
        print(direction,stable(direction*x))
    total=x.sum(-2)
    print('retained across groups',abs(total.sum(-1)).sum((1,2,3))/abs(total).sum((1,2,3,4)))


if __name__=='__main__':
    main()
