"""Compare acquisition and blank-subtracted retrieval at fixed odor-relative times."""
from balanced_valence import DEST,ORDERS,np


def similarity(x,y,collapse=False):
    a,b=np.broadcast_arrays(x,y)
    if collapse:
        a,b=a.sum(-2,keepdims=True),b.sum(-2,keepdims=True)
    axes=(-2,-1)
    scale=np.sqrt(np.sum(a*a,axes)*np.sum(b*b,axes))
    return np.divide(np.sum(a*b,axes),scale,out=np.zeros_like(scale,dtype=float),where=scale>0)


def main():
    with np.load(DEST/'kc_recall.npz') as z:
        x=z['bins'][:5].astype(float)
        ids=z['ids']
        hit=z['lags'][:5]>=0
    x=x[:,:,:,:,[0,1,2,3,5]]-x[:,:,:,:,4:5]
    train=np.empty((5,2,2,2,40,222))
    for s in range(5):
        with np.load(DEST/f'kc_train-{s}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            b=z['bins'].mean(2)
        for i,o in enumerate(ORDERS):
            for a,k in enumerate('AB'):
                t=o.index(k)*140
                train[s,i,:,a]=b[i,:,t:t+40]
    print('no recall',(~x.any((-2,-1))).sum((0,1,2,3)))
    results=[]
    for collapse in (False,True):
        v=similarity(x[:,:,:,:,None],train[:,:,:,None,:,None],collapse).mean(2)
        by_seed=np.stack([row[m].mean(0) for row,m in zip(v,hit)])
        print('collapsed',collapse,'A',by_seed[:,0].round(3),'A-B',(by_seed[:,0]-by_seed[:,1]).mean(0).round(3))
        print('all A natural',v[:,:,:,0,4].mean((1,2)).round(3))
        results.append(v)
    np.savez_compressed(DEST/'kc_similarity.npz',scores=results,hit=hit)


if __name__=='__main__':
    main()
