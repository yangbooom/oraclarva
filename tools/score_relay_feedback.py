"""Summarize reciprocal graph and pose contrasts within each training order."""
from relay_feedback import DEST,np,json,decompose


def summarize(rows):
    by={}
    for s in range(6):
        for l in (1,2):
            for g in ('A+','B+'):
                pair=[]
                for k in (-1,1):
                    tag=f'{s}-{l}-{g}-{k}'
                    with np.load(DEST/f'{tag}.npz') as z:
                        a,b=z['original_path'],z['cut_path']
                    assert a.shape==b.shape==(20000,2,9)
                    m=decompose(np.stack([a.sum(0),b.sum(0)]))
                    np.testing.assert_array_equal(m,rows[tag])
                    # Count totals, not direction choices. Mirror fields enter equally.
                    pair.append(m)
                by[s,l,g]=np.mean(pair,axis=0)
    return np.stack([[by[s,3-l,'B+']-by[s,l,'A+'] for l in (1,2)] for s in range(6)])


if __name__=='__main__':
    x=summarize(json.loads((DEST/'effects.json').read_text()))
    assert x.shape==(6,2,4,9)
    np.testing.assert_array_equal(x[:,:,0],x[:,:,1]+x[:,:,2])
    for i,name in enumerate(['left','right','MDN','forward','PDM','cast_l','cast_r','app','av']):
        y=x[:,:,:,i]
        print(name,'AB/BA total graph path interaction',y.mean(0).round(3).tolist(),
              'abs means',np.abs(y).mean((0,1)).round(3))
    np.save(DEST/'orders.npy',x)
