"""Compare donor-swapped and original sensory exposures without changing recipient RNG."""
from matched_odor_cross import DEST,ORDERS,GROUPS,np


def summarize(s,swap):
    y=np.empty((2,2,3,2,2,4))
    for j,k,g,i,d in np.ndindex(y.shape[:-1]):
        tag=f'{ORDERS[j]}-{2*k-1}-{GROUPS[g]}-{"AB"[i]}-{"AB"[d]}.npz'
        root=DEST/'swap05' if swap else DEST
        donor=5-s if swap else s
        with np.load(root/f'{s}-{tag}') as z,np.load(DEST/f'{donor}-{tag}') as src,np.load(DEST/f'{s}-{tag}') as base:
            assert z['history'].item()==src['history'].item()
            assert z['graph'].item()==base['graph'].item()
            np.testing.assert_array_equal(z['mb'],base['mb'])
            mb=z['mb'].tolist()
            t=z['events'].sum(0,dtype=np.int64)
            m=t[7:]
            y[j,k,g,i,d]=[m[[mb.index(1889),mb.index(196)]].sum(),t[4],
                            m[z['app']].sum()/16-m[z['av']].sum()/12,t[5]+t[6]]
    z=(y[:,:,:2]-y[:,:,2:3]).mean((0,1,4))
    return np.stack((z[0,0]-z[0,1],z[1,1]-z[1,0]))


if __name__=='__main__':
    for s in (0,5):
        for swap in (False,True):
            print(s,swap,summarize(s,swap))
