"""Classify archived A5 starts under the disjoint matching rule, including censoring."""
from collections import deque
from square_body import OUT, np
from score_square_body import contrast, measure
from score_pregoro import trains


def classify(x):
    paths=deque((int(t),) for t in np.flatnonzero(x[:,43]))
    n=len(paths)
    stopped=np.zeros((2,4),int)
    for col in range(42,38,-1):
        nxt=deque()
        for t in np.flatnonzero(x[:,col]):
            while paths and t-paths[0][-1]>900:
                paths.popleft()
                stopped[0,42-col]+=1
            if paths and t-paths[0][-1]>=300:
                nxt.append((*paths.popleft(),int(t)))
        for p in paths:
            stopped[int(p[-1]+900>=len(x)),42-col]+=1
        paths=nxt
    assert list(paths)==trains(x) and n==len(paths)+stopped.sum()
    return np.r_[n,len(paths),stopped.sum(1),stopped.ravel()]


def main():
    ref=np.load(OUT/'metrics.npy')
    x=np.empty((*ref.shape[:-1],12))
    for key in np.ndindex(x.shape[:-1]):
        g,s,i,m,b,h=key
        with np.load(OUT/f'{g}-{s}-{i}-{2*m+b}-{h}.npz') as z:
            trace=z['trace']
            graph=(str(z['graph']),str(z['prefix']))
            if h==0:base=graph
            assert base==graph
        np.testing.assert_allclose(measure(trace),ref[key],atol=1e-8,rtol=0)
        x[key]=classify(trace[1000:])
    np.testing.assert_array_equal(x[...,1],ref[...,3])
    for g in (0,1):
        print('timing',g,'all',x[g].sum((0,1,2,3,4)).astype(int))
        print('by probe',x[g].sum((0,1,2,3)).astype(int))
    print('seed counts',x.sum((0,2,3,4,5)).astype(int))
    a=contrast(np.concatenate((x[...,:4],ref[...,:1]),axis=-1))
    for name,v in [('paired',a[0]),('adjusted',a[0]-a[1])]:
        y=v.reshape(24,5)
        np.testing.assert_allclose(y[:,0],y[:,1:4].sum(1))
        print(name,'means',v.mean(0).round(3))
        print('positive',(y>0).sum(0),'zero',(y==0).sum(0),'joint',(v>0).all((1,2)).sum(0))
        for key in range(4):
            u=y[:,key]*(1 if key<2 else -1)
            print('aligned',key,sum(u*y[:,4]>0),sum(u!=0))
        print('zero completion',y[y[:,1]==0,4].round(2))
        print('by seed',v[:,:, :,1].reshape(6,4),v[...,4].reshape(6,4).round(2))


if __name__=='__main__':
    main()
