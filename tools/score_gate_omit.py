"""Compare matched unrewarded and sugar trials in the same DAN."""
from acquisition_cross import OUT, np


def score(s):
    rows = []
    for prefix in ('gate','omit_gate'):
        with np.load(OUT/f'{prefix}{s}.npz') as z:
            j, = np.flatnonzero(z['ids'].astype(str)=='7057894')
            ticks = z['gates'][...,1,j].sum(-1).mean((0,2))
            magnitude = np.abs(z['credits'][:,:,:,j]).sum((-2,-1)).mean((0,2))
            rows.append((ticks,magnitude))
    sugar, omit = rows
    ratio = np.divide(omit[1],sugar[1],out=np.full(2,np.nan),where=sugar[1]>0)
    return np.array(rows), ratio


if __name__ == '__main__':
    for s in range(6):
        rows, ratio = score(s)
        print(s,rows.round(3).tolist(),ratio.round(4),bool(np.all(ratio>=.5)))
