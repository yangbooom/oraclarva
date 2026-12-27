"""Separate spike count from temporal accumulation in the sugar window."""
import numpy as np


def classify(x):
    count = int(np.count_nonzero(x[:,1]==22))
    peak = x[:,3].max()
    return (3 if peak>8 else 2 if count>8 else int(count>0)), count, peak, x[:,0].min()


if __name__ == '__main__':
    from acquisition_cross import OUT, ORDERS
    assert tuple(ORDERS)==('AB','BA')
    for s in range(6):
        x = np.load(OUT/f'voltage{s}.npz')['traces']
        for arm in ('sugar','omit'):
            rows = []
            for order,odor,t in np.ndindex(2,2,3):
                start = 70000*(odor^order)
                rows.append(classify(x[order,odor+1 if arm=='sugar' else 0,t,start:start+20000]))
            a = np.array(rows)
            print(s,arm,np.bincount(a[:,0].astype(int),minlength=4),
                  np.percentile(a[:,1:],[0,50,100],axis=0).round(2).tolist())
