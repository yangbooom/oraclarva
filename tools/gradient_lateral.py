"""Separate network and path contributions to mirrored lateral differences."""
from n1_paths import split,np


def mirrored(x):
    if x.shape[:5]!=(6,2,2,2,2):
        raise ValueError('expected circuit, order, reinforcement, probe, gradient')
    return (x[:,:,:,:,1]-x[:,:,:,:,0]).mean(1)*np.array([[1,-1],[-1,1]])[...,None]


def main():
    from square_body import OUT
    from balanced_motion import OUT as motion
    import json
    panel=np.load(OUT/'all_paths.npy')
    x=np.stack([panel[...,0,:,:]-panel[...,1,:,:],
                panel[...,5,:,:]-panel[...,6,:,:]],axis=-3)
    n,p=map(mirrored,split(x))
    net=mirrored(x[...,0,0]-x[...,1,1])
    np.testing.assert_array_equal(net,n+p)
    y=np.load(motion/'center.npy').transpose(1,2,0,4,5,3)
    dist=mirrored(y[...,0:1]-y[...,1:2])
    result=json.loads((motion/'score.json').read_text())
    np.testing.assert_allclose(dist[...,0],[*np.stack([r['seed'] for r in result['arms']],axis=1)],atol=1e-8)
    for name,z in [('observed',net),('network',n),('path',p)]:
        print(name,'means',z.mean(0).round(2).tolist(),'joint +/-',
              (z>0).all((1,2)).sum(0),(z<0).all((1,2)).sum(0),
              'positive vs Y',(z*dist>0).sum((0,1,2)),'nonzero',(z!=0).sum((0,1,2)))


if __name__=='__main__':
    main()
