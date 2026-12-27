"""Same trials and orientations for neural, wave and distance diagnostics."""
from square_body import OUT, DEST, np
from score_square_body import contrast


def main():
    y=np.empty((2,6,2,2,2,3,5))
    for g,s in np.ndindex(2,6):
        with np.load(DEST/(('gap-' if g else '')+f'{s}.npz')) as z:
            y[g,s]=z['values'][:,1:].reshape(2,2,2,3,5)
    neural=contrast(y)[...,:3]*[1,1,-1]
    motor=contrast(np.load(OUT/'metrics.npy'))[...,[3,0]]
    z=np.concatenate([neural,motor],axis=-1)
    for u in (z[0],z[0]-z[1]):
        a=u.reshape(24,5)
        print('joint', (u>0).all((1,2)).sum(0))
        print('positive', (a>0).sum(0),'zero',(a==0).sum(0))
        print('value-positive rows', (a[a[:,0]>0]>0).sum(0))
        print('wave/distance', ((a[:,3]*a[:,4])>0).sum(), (a[:,3]!=0).sum())


if __name__=='__main__':
    main()
