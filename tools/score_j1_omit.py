"""Decompose j1 restoration differences at fixed A+ trajectory inputs."""
from score_j1_order_cross import counts,NAMES,DEST,OUT,ORDERS,PAIRS,np,json


def split(original,blank,gap):
    pieces=np.stack((original-gap,original-blank,blank-gap))
    np.testing.assert_array_equal(pieces[0],pieces[1]+pieces[2])
    return pieces


def main():
    x=np.empty((6,2,2,2,2,3,len(NAMES)))
    for s,j,e,i,k in np.ndindex(x.shape[:5]):
        tag=f'{s}-{ORDERS[j]}-{e}-{"AB"[i]}-{2*k-1}-0.npz'
        with np.load(OUT/'panel'/tag) as a,np.load(DEST/tag) as b,np.load(DEST/'omit'/tag) as q:
            np.testing.assert_array_equal(q['ids'],PAIRS)
            old=np.concatenate((a['events'],b['events']),axis=2)
            new=q['events']
            np.testing.assert_array_equal(old[:,0],new[:,0])
            x[s,j,e,i,k]=split(counts(old)[0],counts(new)[1],counts(old)[1])
    y=(x[:,:,:,0]-x[:,:,:,1]).mean((2,3))
    delta=y[:,1]-y[:,0]
    for i,name in enumerate(NAMES):
        print(name,'means',delta[:,:,i].mean(0).round(2),'negative',(delta[:,:,i]<0).sum(0))
        if i==0:
            print('j1 by seed',delta[:,:,i])
            print('AB/BA means',y[:,:,:,i].mean(0))
    np.savez_compressed(DEST/'omit'/'effects.npz',panel=x,names=NAMES)


if __name__=='__main__':
    main()
