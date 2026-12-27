"""Replay the unclassified residual columns separately from the classified ones."""
from dan_residual import run, DEST, ProcessPoolExecutor, np, NAMES

if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        both=np.stack(list(pool.map(run,range(6),[True]*6)))
    with np.load(DEST/'dan_residual.npz') as z:
        original=z['recall']
    np.savez_compressed(DEST/'dan_split.npz',unclassified=both[:,0],classified=both[:,1])
    print(NAMES)
    for x in (both[:,0]-original,both[:,1],both[:,0]+both[:,1]-original):
        print(np.count_nonzero(x,axis=(0,1,2,3)),np.max(abs(x),axis=(0,1,2,3)))
