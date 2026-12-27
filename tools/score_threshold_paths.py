"""Odor-common and differential components in a fixed reward-label orientation."""
import numpy as np
import json


def restore_shared(initial,w):
    if (w.shape!=(2,*initial.shape) or not np.isfinite(w).all() or not np.isfinite(initial).all()
            or np.any(abs(w)>abs(initial)) or np.any(w*initial<0)):
        raise ValueError('expected depression without sign changes')
    loss=abs(initial)-abs(w)
    restored=w+np.sign(initial)*loss.min(0)
    np.testing.assert_allclose(restored[0]-restored[1],w[0]-w[1],atol=1e-12,rtol=0)
    np.testing.assert_allclose(abs(restored).max(0),abs(initial),atol=1e-12,rtol=0)
    return restored


def split(d):
    if d.shape[:2]!=(6,2) or not np.isfinite(d).all():
        raise ValueError('incomplete panel')
    common=(d[:,0]+d[:,1])/2
    specific=(d[:,0]-d[:,1])/2
    aligned=d.copy()
    aligned[:,1]*=-1
    ok=(aligned[...,0]>0)&(aligned[...,1]<0)
    return dict(common_abs=abs(common).sum(0).tolist(),specific_abs=abs(specific).sum(0).tolist(),
                mean=aligned.mean(0).tolist(),seed=aligned.tolist(),positive=ok.sum(0).tolist(),
                joint=int(ok.all(1).sum()))


def summarize(p):
    if p.shape!=(6,2,2,2,2,4,8) or not np.isfinite(p).all():
        raise ValueError('missing history')
    d=(p[:,:,0]-p[:,:,1]).mean((1,3))
    frozen=d[:,:,:2].mean(2)
    blank=d[:,:,2]
    np.testing.assert_array_equal(blank[:,0],blank[:,1])
    return {name:split(x) for name,x in dict(blank=blank,frozen=frozen,net=frozen-blank,
                                             self_path=d[:,:,3],self_net=d[:,:,3]-blank).items()}


if __name__=='__main__':
    from threshold_paths import DEST,NAMES
    result={}
    for file,labels in [('paths',('8','6')),('restored_paths',('8-restored','6-restored')),('br_cut',('8-cut','6-cut'))]:
        path=DEST/(file+'.npz')
        if not path.exists() and file!='paths':
            continue
        with np.load(path) as z:
            assert tuple(z['names'])==NAMES
            for label,p in zip(labels,z['panel'],strict=True):
                result[label]=summarize(p)
                for name,r in result[label].items():
                    print(label,name,np.round(r['common_abs'][:4],2),np.round(r['specific_abs'][:4],2),r['positive'],r['joint'])
    (DEST/'paths_report.json').write_text(json.dumps(result,indent=2))
