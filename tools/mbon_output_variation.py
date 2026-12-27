"""Audit fixed-input restoration and sign variability on short h/j/k output paths."""
import hashlib
import json
import struct

import numpy as np
from scipy.sparse import csr_matrix
from audit_first_heading import ROOT


def graph(s,manifest):
    raw=(ROOT/f'cross_square98/{s}-1-A+.olb').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['graphs'][s]['1A']
    tag,n,e,seed=struct.unpack_from('<8sIII',raw)
    assert tag==b'OLBRAIN1' and seed==s
    a=36+4*(n+1)
    return csr_matrix((np.frombuffer(raw,'<f8',e,a+2*e),np.frombuffer(raw,'<u2',e,a),
                       np.frombuffer(raw,'<u4',n+1,36)),shape=(n,n))


def routes():
    groups=json.loads((ROOT/'dn_timing98/groups.json').read_text())['groups']
    m=json.loads((ROOT/'crossed_weights98/manifest.json').read_text())
    assert m['mbon']==groups['MBON']['skids']
    src=[groups['MBON']['indices'][i] for key in 'hjk' for i in m['columns'][key]]
    assert len(set(src))==8
    ws=[graph(s,m) for s in range(6)]
    result={}
    for name in ('forward','PDM-DN','left','right','MDN'):
        dst=groups[name]['indices']
        assert not set(src)&set(dst)
        paths=[]
        for u in src:
            for j in ws[0][u].indices:
                if u==j:
                    continue
                if j in dst:
                    paths.append((u,int(j)))
                for v in set(ws[0][j].indices)&set(dst):
                    if j!=v:
                        paths.append((u,int(j),int(v)))
        def weights(w):
            return [np.prod([w[i,j] for i,j in zip(path,path[1:])]) for path in paths]
        a=np.array([weights(w) for w in ws])
        assert np.all(a!=0)
        for w in ws[1:]:
            np.testing.assert_array_equal(w.indptr,ws[0].indptr)
            np.testing.assert_array_equal(w.indices,ws[0].indices)
        for w in ws:
            np.testing.assert_array_equal(np.sign(w[src].data),np.sign(ws[0][src].data))
        stats={}
        for length in (2,3):
            keep=[i for i,p in enumerate(paths) if len(p)==length]
            z=a[:,keep]
            variable=np.ptp(np.sign(z),axis=0)>0
            stats[str(length-1)]=dict(paths=len(keep),flip=int(variable.sum()),
                                      varying_relays=sorted({paths[i][1] for i,flip in zip(keep,variable) if flip}),
                                      always_pos=int((z>0).all(0).sum()),always_neg=int((z<0).all(0).sum()),
                                      targets=len({paths[i][-1] for i in keep}),
                                      relays=sorted({paths[i][1] for i in keep}) if length==3 else [])
        result[name]=stats
        print(name,[{k:v for k,v in item.items() if 'relays' not in k} for item in stats.values()])
    return result


def restore():
    folder=ROOT/'hjk_restore98'
    records=json.loads((folder/'rows.json').read_text())
    prev=json.loads((folder/'report.json').read_text())
    data={}
    names=['valence','PDM-DN','forward','left','right','MDN']
    for r in records:
        def net(arm):
            return np.array([r[arm]['triangle'][k]-r[arm]['blank'][k] for k in names])
        data[r['seed'],r['slot'],r['group']]=net('original')-net('restored')
    assert len(data)==24
    x=np.array([[data[s,3-i,'B+']-data[s,i,'A+'] for i in (1,2)] for s in range(6)])
    x[np.abs(x)<1e-12]=0
    avg=x.mean(1)
    avg[np.abs(avg)<1e-12]=0
    for i,name in enumerate(names):
        if i<2:
            np.testing.assert_allclose(avg[:,i],prev[name]['full']['effect']['delta'],atol=1e-12,rtol=0)
        print(name,avg[:,i],avg[:,i].mean(),'both +/-',sum((x[:,:,i]>0).all(1)),
              sum((x[:,:,i]<0).all(1)),'opp',sum(np.prod(x[:,:,i],axis=1)<0))
    print('side difference',avg[:,3]-avg[:,4])
    return dict(names=names,by_order=x.tolist(),means=avg.tolist())


if __name__=='__main__':
    result=dict(restore=restore(),routes=routes())
    (ROOT/'mbon_output_variation98.json').write_text(json.dumps(result,indent=2))
