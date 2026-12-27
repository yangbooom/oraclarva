"""Check prefixes and score displacement directly from node coordinates."""
from choice_cut import DEST, MOTION, A, SOURCE, ORDERS, np, json


def contrast(y):
    if y.shape!=(6,2,2,2,2) or not np.isfinite(y).all():
        raise ValueError('incomplete movement panel')
    weights=np.array([[-1,1],[1,-1]])
    return np.einsum('sibaj,bj,a->sa',y,weights,[1,-1])/2


def verify(arm):
    with np.load(MOTION/'choice.npz') as z:
        ref=z['panel'][0]
    panel=np.empty((*ref.shape[:-1],3))
    for key in np.ndindex(*ref.shape[:-1]):
        s,i,b,a,j=key
        t=int(ref[key][0])
        t=(20000 if t<0 else t+1) if arm=='heading' else 5000
        with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{2*j-1}.npz") as z:
            old=z['trace']
        with np.load(DEST/arm/('-'.join(map(str,key))+'.npz')) as z:
            assert int(z['cut'])==t
            x=z['trace']
        assert x.shape==old.shape==(20000,46) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[:t],old[:t])
        y=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
        axis=y[:-1,6]-y[:-1,12]
        axis/=np.linalg.norm(axis,axis=1)[:,None]
        path=y.mean(1)
        axial=((np.diff(path,axis=0)*axis).sum(1)*axis[:,1]).sum()
        panel[key]=path[-1,1],axial,path[-1,1]-axial
    report=json.loads((DEST/'report.json').read_text())[arm]
    v=np.stack([contrast(p) for p in np.moveaxis(panel,-1,0)])
    np.testing.assert_allclose(v[0],report['cut']['seed'],atol=1e-8)
    np.testing.assert_allclose(v[1]+v[2],v[0],atol=1e-8)
    loss=(contrast(ref[...,6])-v[0]).mean(1)
    np.testing.assert_allclose(loss,report['loss'],atol=1e-8)
    print(arm,'center/axial/lateral',v.mean(1),'loss',loss.mean(),(loss>0).sum())


if __name__=='__main__':
    for arm in ('heading','fixed'):
        verify(arm)
