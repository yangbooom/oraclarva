"""Offline reciprocal motor attribution with matched no-odor neural histories."""
from balanced_dynamic import CACHE,DEST,OUT,ix,np,ThreadPoolExecutor,subprocess,Path,tempfile
from matched_motor_order import identify
from collections import Counter
import json


def first(mask):
    hit=np.flatnonzero(mask)
    return int(hit[0]) if len(hit) else len(mask)


def run(exe,index,key):
    m,s,i,a,j=key
    pair=np.empty((20000,2,53))
    onset=[]
    for b in range(2):
        group=1+2*m+b
        with np.load(OUT/f'{m}-{s}-{i}-{b}-{a}-{j}.npz') as z:
            pair[:,b,:46]=z['trace']
            graph,channel=z['graph'],z['channels']
            assert z['gy']==5000*(2*j-1)
        def read(h):
            with np.load(CACHE/(index[s,i,group,a,h]+'.npz')) as z:
                assert z['graph']==graph and z['channels']==channel
                return z['events'][:,:7]
        x=read(5+j)
        pair[:,b,46:]=x
        np.testing.assert_array_equal(x[:,5:].any(1),pair[:,b,45])
        onset.append(first((x[:,:5]!=read(4)[:,:5]).any(1)))
    t=first((pair[:,0,:39]!=pair[:,1,:39]).any(1))
    result=dict(key=key,xyz=t,onset=onset,
        y=float((pair[-1,0,1:39:3]-pair[-1,1,1:39:3]).mean()*1e6*(2*j-1)*(1-2*m)*(1-2*a)))
    if t==20000:
        return dict(**result,driver='none')
    diff=(pair[:t+1,0,46:51]!=pair[:t+1,1,46:51]).any(0)
    mask=int(diff[:2].any())+2*int(diff[2])+4*int(diff[3])+24*int(diff[4])
    base=ix.base.ROOT/f'data/local/research98/seed{s}'
    raw=subprocess.check_output([exe,base,str(mask)],input=pair[:t+1].tobytes())
    v=list(map(int,raw.split()))
    assert v[4]==t and 0<=v[0]<=t
    return dict(**result,driver=identify(v[5:]),times=v[:5],masks=v[5:],
                exposed=min(onset)<=v[0])


def main(root):
    exe=ix.base.build(root,driver='motor_prefix')
    with np.load(DEST/'dynamic.npz') as z:
        index={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(lambda key:run(exe,index,key),np.ndindex(2,6,2,2,2)))
    y=np.zeros((2,6,2))
    for r in rows:
        m,s,i,a,j=r['key']
        y[m,s,a]+=r['y']/2
    ref=json.loads((OUT/'score.json').read_text())
    np.testing.assert_allclose(y,[r['seed'] for r in ref['arms']],atol=1e-8)
    print(Counter((r['driver'],r.get('exposed')) for r in rows))
    (OUT/'prefix.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
