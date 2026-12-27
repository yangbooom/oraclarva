"""First pose response to moving the same training pulses, by gradient sign."""
from balanced_motion import OUT, DEST, np
from gradient_prefix import first


def main():
    times=np.empty((2,6,2,2,2,2),int)
    same_prefix=np.zeros(times.shape[:-1],bool)
    for key in np.ndindex(times.shape[:-1]):
        rows=[]
        for j in range(2):
            name='-'.join(map(str,(*key,j)))+'.npz'
            with np.load(OUT/name) as p,np.load(DEST/'motion_gap'/name) as g:
                assert p['channels']==g['channels'] and p['gy']==g['gy']==5000*(2*j-1)
                assert p['graph']!=g['graph']
                x,y=p['trace'][:,:39],g['trace'][:,:39]
                t=first((x!=y).any(1))
                times[key+(j,)]=t
                rows.append((x[:t+1],y[:t+1]))
        same_prefix[key]=times[key][0]<20000 and all(np.array_equal(a,b) for a,b in zip(*rows))
    for m in range(2):
        print(m,'changed per seed',(times[m]<20000).sum((1,2,3,4)),
              'both', (times[m]<20000).all(-1).sum(),'identical prefix',same_prefix[m].sum())
    np.savez_compressed(DEST/'motion_gap'/'timing_onset.npz',times=times,same_prefix=same_prefix)


if __name__=='__main__':
    main()
