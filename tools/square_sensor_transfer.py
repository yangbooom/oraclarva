"""Compare A6, sensory 9 and A5 counts in a common delay-adjusted window."""
from square_body import OUT,np
from score_square_body import contrast


def main():
    a=np.zeros((2,6,2,2,2,3,4))
    for g,s,i,m,b,h in np.ndindex(*a.shape[:-1]):
        with np.load(OUT/'axial'/f'{g}-{s}-{i}-{2*m+b}-{h}.npz') as z:
            e=z['events']
        a[g,s,i,m,b,h]=[e[1000:10428,j].sum() for j in (18,9,43)]+[e[1572:,17].sum()]
    y=contrast(a)
    dist=contrast(np.load(OUT/'metrics.npy'))[...,0]
    for x,d in [(y[0],dist[0]),(y[0]-y[1],dist[0]-dist[1])]:
        print('mean',x.mean(0).round(3).tolist())
        print('positive', (x>0).sum((0,1,2)), 'nonzero',(x!=0).sum((0,1,2)),
              'agrees',(x*d[...,None]>0).sum((0,1,2)))
        print('A6 vs 9 nonzero and same',np.count_nonzero(x[...,0]*x[...,1]),
              (x[...,0]*x[...,1]>0).sum())


if __name__=='__main__':
    main()
