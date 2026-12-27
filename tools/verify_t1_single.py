"""Verify saved T1 intervention and its causal latency from neural-only replay."""
from t1_single import OUT,SOURCE,ix,json,np,single
from wave_follow import DEST
from hashlib import sha256
from steering_bend import bend
from audit_movement_exposure import concentrations


def measure(x,y,delay):
    if x.shape!=y.shape or x.shape!=(20000,46) or not np.isfinite(x).all():
        raise ValueError('incomplete trace')
    a=np.flatnonzero(y[:,39])
    stop=min(len(x),int(a[0])+delay) if len(a) else len(x)
    np.testing.assert_array_equal(x[:stop],y[:stop])
    delta=(x[:,:39]-y[:,:39]).reshape(-1,13,3)*1e6
    dist=np.linalg.norm(delta.mean(1)[:,:2],axis=1)
    return dict(peak=float(dist.max()),end=float(dist[-1]),dy=float(delta[-1,:,1].mean()),
                events=int(np.count_nonzero(x[:,39:]!=y[:,39:])),
                latency=int(np.flatnonzero(dist)[0]-a[0]) if dist.any() else None)


def main():
    with np.load(DEST/'t1_duplicate_lif.npz') as z:
        y=z['events']
        delay=int(np.flatnonzero((y[0]!=y[1]).any(1))[0]-np.flatnonzero(y[0,:,150])[0]+1)
    assert delay==1719
    rows=[]
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}/thoracic.lif'
        digest=sha256(single(base.read_text()).encode()).hexdigest()
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        for k in (-1,1):
            name=f'{s}-AB-B+-{k}.npz'
            ref,=[r for r in refs if (r['order'],r['arm'],r['sign'])==('AB','B+',k)]
            with np.load(OUT/name) as z,np.load(SOURCE/name) as b:
                assert z['thorax'].item()==digest and z['graph'].item()==ref['graph']
                assert z['gy'].item()==k*5000
                x,y=z['trace'],b['trace']
                row=measure(x,y,delay)
                assert bend(x)==bend(y)
                width=float((base.parent/'body.params').read_text().split()[21])/1000
                def first(mask):
                    return int(np.flatnonzero(mask)[0]) if mask.any() else None
                row['sensory']=first((concentrations(x,k,width)!=concentrations(y,k,width)).any(1))
                row['cast']=first(x[:,45]!=y[:,45])
                dist=np.linalg.norm((x[:,:39]-y[:,:39]).reshape(-1,13,3).mean(1)[:,:2],axis=1)*1e6
                row['um1']=first(dist>1)
                row['um100']=first(dist>100)
                rows.append(row)
    for key in rows[0]:
        print(key,[round(r[key],5) if r[key]!=None else None for r in rows])
    mirror=np.diff(np.array([r['dy'] for r in rows]).reshape(6,2),axis=1).ravel()
    print('mirror',mirror,'support',sum(max(r['end'] for r in rows[i:i+2])>1 for i in range(0,12,2)))
    (OUT/'verified.json').write_text(json.dumps(dict(rows=rows,mirror=mirror.tolist()),indent=2))


if __name__=='__main__':
    main()
