"""Decompose matched A reward and omission contrasts in archived body regions."""
from matched_a import DEST, ORDERS, ARMS, graph_for, ix, json, np

NAMES=('center','front','mid','rear','tail','trunk','trunk_axial_y','trunk_lateral_y','shape','signed_advance')


def measure(x):
    assert x.shape==(20000,46) and np.isfinite(x).all()
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    y=p[-1,:,1]
    assert np.max(abs(p[0,:,1]))<1e-8
    axis=p[:-1,6]-p[:-1,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    trunk=p[:,4:11].mean(1)
    forward=(np.diff(trunk,axis=0)*axis).sum(1)
    axial=forward@axis[:,1]
    return np.array([y.mean(),y[:4].mean(),y[4:10].mean(),y[10:].mean(),y[-1],
                     trunk[-1,1],axial,trunk[-1,1]-axial,y.mean()-trunk[-1,1],forward.sum()])


def main():
    data={g:np.zeros((6,2,len(NAMES))) for g in ARMS}
    reference=json.loads((DEST/'report.json').read_text())['center']
    for s in range(6):
        channels=set()
        for j,o in enumerate(ORDERS):
            for g in ARMS:
                for k in (-1,1):
                    with np.load(DEST/f'{s}-{o}-{g}-{k}.npz') as z:
                        assert z['gy'].item()==5000*k and z['graph'].item()==ix.base.digest(graph_for(s,o,g))
                        channels.add(z['channels'].item())
                        data[g][s,j]+=k*measure(z['trace'])
        assert len(channels)==1
    for g in ARMS:
        np.testing.assert_allclose(data[g][:,:,0],reference['arms']['A'][g]['orders'],atol=1e-8,rtol=0)
    report={}
    for name,v in [('M4',data['A+']-data['B+']),('A+ minus omit',data['A+']-data['omit']),
                   ('B+ minus omit',data['B+']-data['omit'])]:
        if name=='M4':
            np.testing.assert_allclose(v[:,:,0],reference['M4']['orders'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(v[:,:,0],v[:,:,1:4]@np.array([4,6,3])/13,atol=1e-9)
        np.testing.assert_allclose(v[:,:,0],v[:,:,6:9].sum(axis=2),atol=1e-9)
        a=v.mean(1)
        print(name, NAMES)
        print('seeds',a.round(2),'mean',a.mean(0).round(3),'positive',(a>0).sum(0),
              'both', (v>0).all(axis=1).sum(axis=0),'orders',v.mean(0).round(2))
        print('weighted',a.mean(0)[1:4]*[4,6,3]/13)
        report[name]=v.tolist()
    (DEST/'regions.json').write_text(json.dumps(dict(metrics=NAMES,orders=ORDERS,results=report),indent=2))


if __name__=='__main__':
    main()
