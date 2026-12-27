"""Paired physical diagnostics, including partial panels without scoring preference."""
from matched_pregoro_loop import OUT,A,SOURCE,ORDERS,GROUPS,np,json,product
from score_pregoro import trains


def metrics(x):
    center=x[:,:39].reshape(-1,13,3).mean(1)
    return np.array([x[:,44].sum(),len(trains(x)),x[:,45].sum(),
                     np.linalg.norm(center[-1,:2]-center[0,:2])*1e6])


def main():
    rows=[]
    for a,s,o,g,k in product('AB',range(6),ORDERS,GROUPS,(-1,1)):
        name=f'{s}-{o}-{g}-{k}.npz'
        target=OUT/f'{a}-{name}'
        if not target.is_file():
            continue
        with np.load(target) as z,np.load((A if a=='A' else SOURCE)/name) as ref:
            x,y=z['trace'],ref['trace']
            assert x.shape==(20000,53) and y.shape==(20000,46)
            diff=np.flatnonzero((x[:,:39]!=y[:,:39]).any(1))
            rows.append(dict(key=[a,s,o,g,k],first=int(diff[0]) if len(diff) else None,
                             baseline=metrics(y).tolist(),cut=metrics(x).tolist()))
    if not rows:
        raise ValueError('no completed trials')
    d=np.array([r['cut'] for r in rows])-np.array([r['baseline'] for r in rows])
    print(len(rows),'of 144. A6, trains, cast, displacement um')
    print('decreased',(d<0).sum(0),'increased',(d>0).sum(0),'mean',d.mean(0))
    (OUT/'motion.json').write_text(json.dumps(dict(complete=len(rows)==144,rows=rows),indent=2))


if __name__=='__main__':
    main()
