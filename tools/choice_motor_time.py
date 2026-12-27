"""Time ordering of changes to direct A1 inputs, detection and displacement."""
from choice_neural import DEST, np, ARMS


def first(mask):
    return np.where(mask.any(-1),mask.argmax(-1),mask.shape[-1])


if __name__=='__main__':
    with np.load(DEST/'detector.npz') as z:
        v=z['events']
    with np.load(DEST/'recast.npz') as z:
        y=z['moments'][...,1].reshape(2,6,16)
        t=z['moments'][...,0].reshape(y.shape)
    np.testing.assert_array_equal(first(v[:,:,:,0,:,0]!=v[:,:,:,3,:,0]),t)
    m=first(v[:,:,:,0,:,1]!=v[:,:,:,3,:,1])
    for i,arm in enumerate(ARMS[1:]):
        valid=y[i]<20000
        early=valid&(y[i]<t[i])
        print(arm,'before both',np.sum(early&(y[i]<m[i])),'direct before detection',
              np.sum(m[i]<t[i]),'direct before motion among early',np.sum(early&(m[i]<y[i])),
              'same tick',np.sum(early&(m[i]==y[i])))
        print('early by seed',early.sum(1),'earlier than both',(early&(y[i]<m[i])).sum(1))
