"""Effect of trace removal on firing during the original recorded A+ paths."""
from score_j1_order_cross import counts,NAMES,DEST,OUT,ORDERS,PAIRS,np,json


def first_odor_effect(x):
    if x.shape!=(6,2,2,2,2,len(NAMES)) or not np.isfinite(x).all():
        raise ValueError('incomplete reset panel')
    v=(x[:,:,:,0]-x[:,:,:,1]).mean((2,3))
    v[:,1]*=-1
    return v


def main():
    x=np.empty((6,2,2,2,2,len(NAMES)))
    for s,j,e,i,k in np.ndindex(x.shape[:5]):
        tag=f'{s}-{ORDERS[j]}-{e}-{"AB"[i]}-{2*k-1}-0.npz'
        with np.load(OUT/'panel'/tag) as a,np.load(DEST/tag) as b,np.load(DEST/'reset'/tag) as q:
            np.testing.assert_array_equal(q['ids'],PAIRS)
            old=np.concatenate((a['events'],b['events']),axis=2)
            new=q['events']
            np.testing.assert_array_equal(old[:,0],new[:,0])
            x[s,j,e,i,k]=counts(new)[1]-counts(old)[1]
    v=first_odor_effect(x)
    for i,name in enumerate(NAMES):
        z=v[:,:,i]
        print(name,z.mean(0),int((z>0).all(1).sum()),int((z<0).all(1).sum()))
        if name=='j1':
            print(z)
    np.savez_compressed(DEST/'reset'/'report.npz',delta=x,effect=v,names=NAMES)


if __name__=='__main__':
    main()
