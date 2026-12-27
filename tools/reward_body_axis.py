"""Decompose existing mirror displacement into axial, transverse and shape terms."""
import numpy as np
from early_uniform_forward import read,ROOT
import json


def split(x):
    p=x.reshape(-1,13,3)[:,:,:2]*1e6
    trunk=p[:,4:11].mean(1)
    axis=p[:-1,6]-p[:-1,12]
    length=np.linalg.norm(axis,axis=1)
    if not np.all(length>0):
        raise ValueError('undefined axis')
    axis/=length[:,None]
    # Initial y is zero. Keep the first stored sample separate.
    axial=((np.diff(trunk,axis=0)*axis).sum(1)*axis[:,1]).sum()
    lateral=trunk[-1,1]-trunk[0,1]-axial
    center=p[-1,:,1].mean()
    initial=p[0,:,1].mean()
    shape=center-trunk[-1,1]-(initial-trunk[0,1])
    return np.array([center,axial,lateral,shape,initial,p[-1,12,1]])


def panel(mode):
    rows=[]
    for s in range(6):
        diffs=[]
        for i in [1,2]:
            for k in [-1,1]:
                a=split(read(s,i,'A+',k,mode)[0])
                b=split(read(s,3-i,'B+',k,mode)[0])
                diffs.append(k*(a-b)*(1 if mode=='A' else -1))
        rows.append(np.sum(diffs,axis=0)/2)
    v=np.stack(rows)
    np.testing.assert_allclose(v[:,0],v[:,1:5].sum(1),atol=1e-9)
    print(mode,v.round(2),v.mean(0).round(2),np.sum(v>0,axis=0))
    return v.tolist()


if __name__=='__main__':
    result={mode:panel(mode) for mode in ['A','B','onset']}
    (ROOT/'reward_axis98.json').write_text(json.dumps(result,indent=2))
