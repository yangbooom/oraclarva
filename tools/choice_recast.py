"""Partition original-minus-cut motion at first bilateral detector disagreement."""
from choice_neural import read, ARMS, DEST, np
from verify_choice_cut import contrast,json


def motion(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    center=p.mean(1)
    axis=p[:-1,6]-p[:-1,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    axial=np.r_[0.,np.cumsum((np.diff(center,axis=0)*axis).sum(1)*axis[:,1])]
    return np.column_stack((axial,center[:,1]-axial))


def split(a,b,y):
    def first(v):
        t=np.flatnonzero(v)
        return t[0] if t.size else len(v)
    diff=a!=b
    t=first(diff[:,5:7].any(1))
    onset=first(abs(y.sum(1))>=1)
    before=y[t-1] if t else np.zeros(2)
    ticks=[t,onset,first(diff[:,5:7].any(1)&(a[:,5:7].any(1)!=b[:,5:7].any(1))),
           first(diff[:,:2].any(1)),first(diff[:,2:5].any(1))]
    return np.array(ticks),np.stack((before,y[-1]-before))


def main():
    report=json.loads((DEST/'report.json').read_text())
    shape=(6,2,2,2,2)
    moments=np.empty((2,*shape,5),int)
    panel=np.empty((2,*shape,2,2))
    for key in np.ndindex(shape):
        with np.load(DEST/'neural'/('-'.join(map(str,key))+'.npz')) as z:
            a=z['events']
        for i,arm in enumerate(ARMS):
            x,t=read(key,arm)
            np.testing.assert_array_equal(a[i,:,5:7].any(1),x[:,45])
            if not i:
                ref=motion(x)
                continue
            np.testing.assert_array_equal(a[i,:t],a[0,:t])
            idx=(i-1,*key)
            moments[idx],panel[idx]=split(a[0],a[i],ref-motion(x))
    for i,arm in enumerate(ARMS[1:]):
        t,y,u,lr,m=np.moveaxis(moments[i],-1,0)
        valid=y<20000
        print(arm,'changed,detector,before,same,after,hidden',valid.sum(),(t<20000).sum(),
              ((y<t)&(t<20000)).sum(),(valid&(t==20000)).sum(),(valid&(y>=t)).sum(),(t<u).sum())
        print('prior LR/axial',((lr<y)&valid).sum(),((m<y)&valid).sum())
        values=np.array([[contrast(panel[i,...,j,k]) for k in range(2)] for j in range(2)])
        r=report[arm]
        np.testing.assert_allclose(values.sum((0,1)),np.subtract(r['original']['seed'],r['cut']['seed']),atol=1e-8)
        print('before/after by axial/lateral',values.mean(2).round(3))
    np.savez_compressed(DEST/'recast.npz',moments=moments,parts=panel)


if __name__=='__main__':
    main()
