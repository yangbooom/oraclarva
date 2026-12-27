"""Signed synaptic event sums for direct PDM inputs on fixed odor histories."""
import numpy as np
import json


def project(counts,weights,relay):
    if (counts.shape!=(2,6,2,2,2,2,3,84) or weights.shape!=(6,84) or
            relay.shape!=(84,) or relay.dtype!=bool or relay.sum()!=16 or
            not np.isfinite(counts).all() or counts.min()<0 or not np.isfinite(weights).all()):
        raise ValueError('invalid afferent panel')
    np.testing.assert_array_equal(counts[:,:,:,:,0,:,-1],counts[:,:,:,:,1,:,-1])
    net=counts[...,:2,:].mean(-2)-counts[...,2,:]
    delta=(net[:,:,:,0]-net[:,:,:,1]).mean((2,4))
    signed=delta*weights[None,:,None,:]
    variable=np.ptp(np.sign(weights),axis=0)>0
    groups={'all':np.ones(84,bool),'relay':relay,'other':~relay,
            'variable':variable,'stable':~variable}
    out={k:signed[...,mask].sum(-1) for k,mask in groups.items()}
    for a,b in [('relay','other'),('variable','stable')]:
        np.testing.assert_allclose(out[a]+out[b],out['all'],atol=1e-9,rtol=0)
    return out


def summarize(x):
    common=x.mean(1)
    specific=(x[:,0]-x[:,1])/2
    return dict(common=float(abs(common).sum()),specific=float(abs(specific).sum()),
                negative_both=int(((x[:,0]<0)&(x[:,1]>0)).sum()),seed=x.tolist())


if __name__=='__main__':
    from threshold_paths import DEST
    with np.load(DEST/'afferents.npz') as z:
        assert len(set(z['ids']))==84
        out=project(z['counts'],z['weights'],z['relay'])
        print('variable',np.count_nonzero(np.ptp(np.sign(z['weights']),axis=0)))
    result={}
    for h,label in enumerate(('8','6')):
        result[label]={k:summarize(v[h]) for k,v in out.items()}
        for name,r in result[label].items():
            print(label,name,round(r['common'],2),round(r['specific'],2),r['negative_both'])
    (DEST/'afferents.json').write_text(json.dumps(result,indent=2))
