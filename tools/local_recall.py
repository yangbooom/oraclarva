"""Order-balanced local trunk contributions to learned y displacement."""
import json
import numpy as np
import cross_indexed_order as cross


def project(x):
    xy = x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    axis = np.vstack(([1.,0.], xy[:-1,5]-xy[:-1,7]))
    norm = np.linalg.norm(axis,axis=1)
    if np.any(norm == 0):
        raise ValueError('undefined tangent')
    axis /= norm[:,None]
    step = np.diff(xy[:,6],axis=0,prepend=xy[:1,6])
    step[0,1] = xy[0,6,1]
    along = (step*axis).sum(axis=1)*axis[:,1]
    parts = np.cumsum(np.column_stack((along,step[:,1]-along)),axis=0)
    np.testing.assert_allclose(parts.sum(axis=1),xy[:,6,1],atol=1e-8,rtol=0)
    return parts


def run():
    out = []
    for s in range(6):
        slots = []
        for root in (cross.FIRST,cross.DEST):
            folder = root/'intact/paired'/f'seed{s}'
            slot = {}
            for g in ('A+','B+'):
                for o in 'AB':
                    for k in (-1,1):
                        with np.load(folder/f'{g}{o}_{k}.npz') as z:
                            slot[g,o,k] = project(z['trace'])[4999::5000]
            slots.append(slot)
        def score(i,j,odor):
            scores = []
            for left,right in (slots,slots[::-1]):
                merged = {k:float((left if k[0]=='A+' else right)[k][i,j]) for k in left}
                scores.append(cross.base.d.memory_score(merged)[odor])
            return np.mean(scores)
        out.append([[[score(i,j,o) for j in range(2)] for i in range(4)] for o in 'AB'])
    return np.array(out)


if __name__=='__main__':
    data = run()
    print(data.mean(axis=0),data[:,:,3,1])
    (cross.DEST/'local_recall.json').write_text(json.dumps(data.tolist()))
