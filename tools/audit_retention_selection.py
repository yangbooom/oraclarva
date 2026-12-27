"""Selection-only contrast on existing 20 s summaries. No onset window rescaling."""
from audit_bilateral_mean import histories, RUN, np

OUT=RUN/'matched_retention98'


def delta(name):
    with np.load(OUT/f'{name}.npz') as z:
        x=z['panel']
    assert x.shape==(6,2,2,2,2,2,2,4) and np.isfinite(x).all()
    gain=x[:,:,:,:,0]-x[:,:,:,:,1]
    diff=gain[:,:,:,0]-gain[:,:,:,1]
    diff[...,1,:]*=-1
    return diff.mean(2)[...,:2]


def main():
    c=histories()
    a=c[0].copy()
    t=np.full(48,-1)
    for i,v in enumerate(c):
        a+=.001*(v-a)
        t[(t<0)&((v-a).min(1)*48000>=150)]=i
    with np.load(OUT/'onset.npz') as z:
        np.testing.assert_array_equal(t.reshape(6,2,2,2),z['starts'])
    keep=t.reshape(6,2,2,2)>=0
    assert keep.sum()==30 and (keep.sum((2,3))[:,0]==keep.sum((2,3))[:,1]).all()
    orig,alt,blank=map(delta,['transfer','cross','uniform'])
    # Index by donor and test odor separately. B donors use cross for A and original for B.
    y=np.stack((orig,alt),axis=3)
    y[:,:,:,0,1]=alt[:,:,:,1]
    y[:,:,:,1,1]=orig[:,:,:,1]
    for tag,v in [('raw',y),('uniform-subtracted',y-blank[:,:,:,None])]:
        all6=v.mean((1,2,3))
        chosen=np.stack([np.mean([v[s,i][keep[s,i]].mean(0) for i in range(2)],0)
                         for s in range(6) if keep[s].any()])
        print(tag,'A(value,PDM) B(value,PDM)')
        np.testing.assert_allclose(v.mean((0,1,2,3)),(30*v[keep].mean(0)+18*v[~keep].mean(0))/48)
        for name,x in [('all6',all6),('same5',all6[:5]),('selected5',chosen),
                       ('within5',chosen-all6[:5]),('pooled30',v[keep]),('pooled18',v[~keep])]:
            print(name,x.mean(0).round(5).tolist())
            if name in ('all6','same5','selected5'):
                ok=(x[...,0]>0)&(x[...,1]<0)
                print('joint',ok.sum(0),ok.all(1).sum())


if __name__=='__main__':
    main()
