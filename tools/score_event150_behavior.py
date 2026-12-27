"""Verify common drive change and compare aligned casts and matched AB gradients."""
from event150 import DEST,SOURCE,ix,np,json,change,graph_for,extract,events
from indexed_kinematics import components
from score_pregoro import trains
from hashlib import sha256


def preference(values):
    if values.shape!=(6,2,2,2) or not np.isfinite(values).all():
        raise ValueError('expected seed x condition x B+/omit x sign')
    mirror=values[:,:,:,1]-values[:,:,:,0]
    d=mirror[:,:,0]-mirror[:,:,1]
    inc=d[:,1]-d[:,0]
    joint=int(((inc>0)&(d[:,1]>0)).sum())
    return dict(arms=mirror.mean(0).tolist(),values=d.tolist(),means=d.mean(0).tolist(),
                joint=joint,supported=bool(joint>=5 and inc.mean()>0 and d[:,1].mean()>0))


def verify(s):
    root=ix.base.ROOT/f'data/local/research98/seed{s}'
    assert ix.base.verify(root)['seed']==s
    digest=sha256(change((root/'muscles.map').read_text()).encode()).hexdigest()
    with np.load(DEST/f'{s}.npz') as z:
        assert z['muscles'].item()==digest and z['gy'].item()==0
        assert z['channels'].item()==ix.base.digest(root/'brain.orn')
        assert z['graph'].item()==ix.base.digest(root/'brain.olb')
        nodes,casts,waves=extract(z['trace'])
    with np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as ref:
        np.testing.assert_array_equal(casts,ref['casts'])
        rows=events(ref['nodes_um'],casts,[ref[f'spikes_A{i}'] for i in range(5,0,-1)],nodes,waves)
    return digest,rows


def turns():
    pairs=[verify(s) for s in range(6)]
    rows=[r for _,r in pairs]
    assert rows==json.loads((DEST/'turns.json').read_text())
    assert list(map(len,rows))==[5,4,5,4,3,4]
    angles=np.array([[np.median([v[k] for v in row]) for k in ('rear10','cut10')] for row in rows])
    good=int(((angles[:,1]>angles[:,0])&(angles[:,1]>=30)).sum())
    return dict(angles=angles.tolist(),good=good,supported=good>=5),[h for h,_ in pairs]


def fields(digests,folder_out=DEST,hold_digest=None):
    y=np.zeros((6,2,2,2))
    waves=np.zeros_like(y)
    for s in range(6):
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        for i,arm in enumerate(('B+','omit')):
            for j,k in enumerate((-1,1)):
                name=f'{s}-AB-{arm}-{k}.npz'
                r,=[v for v in refs if (v['order'],v['arm'],v['sign'])==('AB',arm,k)]
                for c,folder in enumerate((SOURCE,folder_out)):
                    with np.load(folder/name) as z:
                        if c:
                            assert z['graph'].item()==r['graph']==ix.base.digest(graph_for(s,'AB',arm))
                            assert z['channels'].item()==r['channels'] and z['gy'].item()==5000*k
                            assert z['muscles'].item()==digests[s]
                            if hold_digest is not None:
                                assert z['hold'].item()==hold_digest
                        x=z['trace']
                    assert x.shape==(20000,46) and np.isin(x[:,39:],[0,1]).all()
                    m=components(x)
                    if not c:
                        assert m==r['metrics']
                    y[s,c,i,j]=m['center']
                    waves[s,c,i,j]=len(trains(x))
    return dict(**preference(y),y=y.tolist(),waves=waves.sum((0,2,3)).tolist())


if __name__=='__main__':
    turn,digests=turns()
    print(turn)
    field=fields(digests)
    print({k:v for k,v in field.items() if k!='y'})
    (DEST/'behavior.json').write_text(json.dumps(dict(turn=turn,field=field),indent=2))
