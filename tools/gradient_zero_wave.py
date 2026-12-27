"""Split matched Y into posterior motion and anterior geometry at fixed wave contrast."""
from balanced_motion import OUT,np,json
from square_completion import classify


def parts(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    rear=p[:,6:].mean(1)
    axis=p[:,6]-p[:,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    step=np.diff(rear,axis=0)
    speed=(step*axis[:-1]).sum(1)
    f=p[-1]
    # Straighten the anterior six links about node 6 on the posterior axis.
    ell=np.linalg.norm(np.diff(f[:7],axis=0),axis=1)
    lever=ell@np.arange(1,7)/13
    bend=(f[:6,1]-f[6,1]).sum()/13-lever*axis[-1,1]
    pivot=6/13*(f[6,1]-rear[-1,1])
    return np.stack((speed,(np.diff(p.mean(1),axis=0)*axis[:-1]).sum(1))),axis[:-1,1],np.array([classify(x)[1],f[:,1].mean(),rear[-1,1],
        pivot+lever*axis[-1,1],bend,np.degrees(np.arctan2(axis[-1,1],-axis[-1,0]))])


def main():
    panel=np.empty((2,6,2,2,2,12))
    for m,s,i,a,j in np.ndindex(panel.shape[:-1]):
        pair=[]
        for b in range(2):
            with np.load(OUT/f'{m}-{s}-{i}-{b}-{a}-{j}.npz') as z:
                pair.append(parts(z['trace']))
        (u,p,x),(v,q,y)=pair
        speed=((u-v)*(p+q)/2).sum(1)
        heading=((p-q)*(u+v)/2).sum(1)
        delta=x-y
        side=delta[[2,1]]-speed-heading
        np.testing.assert_allclose(delta[1],delta[2]+delta[3]+delta[4],atol=1e-8,rtol=0)
        panel[m,s,i,a,j]=np.r_[delta,speed[0],heading[0],side[0],speed[1],heading[1],side[1]]*(1-2*m)*(1-2*a)*(2*j-1)
    z=panel.sum(4).mean(2)
    ref=json.loads((OUT/'score.json').read_text())
    np.testing.assert_allclose(z[...,1],[r['seed'] for r in ref['arms']],atol=1e-8,rtol=0)
    zero=z[...,0]==0
    exact=(panel[...,0]==0).all((2,4))
    print('zero',zero.sum(),'exact',exact.sum())
    for m,s,a in np.argwhere(zero):
        print(m,s,a,exact[m,s,a],z[m,s,a,1:].round(2))
    for mask in (zero,exact,zero&~exact):
        y=z[mask][:,1:]
        if not len(y):continue
        print('n',len(y),'median abs',np.median(abs(y),0).round(2),'absolute totals',abs(y).sum(0).round(2),
              'same',((y[:,0,None]*y)>0).sum(0))
if __name__=='__main__':
    main()
