"""Separate positive axial travel from alignment to the B gradient, per paired trial."""
from verify_matched_movement import DEST,ARMS,ORDERS,trains,np,json,components


def travel(x,k):
    ref=components(x)
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    center=xy.mean(axis=1)
    delta=np.diff(center,axis=0,prepend=center[:1])
    delta[0,1]=center[0,1]
    axis=np.vstack(([1.,0.],xy[:-1,6]-xy[:-1,12]))
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    advance=np.maximum(0,(delta*axis).sum(1))
    direction=k*axis[:,1]
    length=advance.sum()
    if not length>0:
        raise ValueError('undefined travel-weighted heading')
    net=advance@direction
    np.testing.assert_allclose(net,k*ref['forward'],atol=1e-9)
    paths=trains(x)
    active=np.zeros(len(x),bool)
    for path in paths:
        active[path[0]:path[-1]+1]=True
    return dict(waves=len(paths),length=length,alignment=net/length,net=net,
                during=advance[active]@direction[active],outside=advance[~active]@direction[~active],
                during_length=advance[active].sum(),back=k*ref['backward'],side=k*ref['lateral'],
                center=k*ref['center'])


def difference(a,b):
    size=(a['length']-b['length'])*(a['alignment']+b['alignment'])/2
    angle=(a['alignment']-b['alignment'])*(a['length']+b['length'])/2
    result={k:a[k]-b[k] for k in a}
    np.testing.assert_allclose(size+angle,result['net'],atol=1e-9)
    np.testing.assert_allclose(size+angle+result['back']+result['side'],result['center'],atol=1e-9)
    return dict(result,size=size,angle=angle)


def main():
    rows=[]
    for s in range(6):
        for o in ORDERS:
            for k in (-1,1):
                m={}
                for g in ARMS:
                    with np.load(DEST/f'{s}-{o}-{g}-{k}.npz') as z:
                        m[g]=travel(z['trace'],k)
                for g in ARMS[1:]:
                    rows.append(dict(seed=s,order=o,sign=k,against=g,**difference(m['B+'],m[g])))
    for g in ARMS[1:]:
        group=[v for v in rows if v['against']==g]
        print(g)
        for key in ('waves','length','alignment','size','angle','net','during','outside','during_length','back','side','center'):
            z=np.array([v[key] for v in group]).reshape(6,4).sum(1)/2
            print(key,round(z.mean(),4),np.round(z,3))
        more=[r for r in group if r['waves']>0]
        print('more',len(more),'longer',sum(r['length']>0 for r in more),'aligned',sum(r['alignment']>0 for r in more),'better',sum(r['center']>0 for r in more))
    (DEST/'propulsion.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
