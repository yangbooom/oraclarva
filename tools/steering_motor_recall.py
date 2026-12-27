"""Frozen graph recall at each anatomically selected descending cell."""
from steering_motor_paths import DEST, REPLAY, json, np
from probe_indexed_steering import SOURCE


def contrast(y,mode):
    def net(slot,arm):
        a=y[str(slot),arm,mode,'B']
        b=y[str(slot),arm,'blank','A']
        np.testing.assert_array_equal(a[:1000],b[:1000])
        return (a[1000:3000].astype(float)-b[1000:3000]).sum(axis=0)/2
    return np.mean([net(3-j,'B+')-net(j,'A+') for j in (1,2)],axis=0)


def main():
    rows=json.loads((DEST/'motor_routes.json').read_text())
    skids=sorted({r['source'] for r in rows if r['minimum']>=3})
    data=[]
    for s in range(6):
        with np.load(REPLAY/f'{s}.npz') as z,np.load(SOURCE/f'{s}.npz') as ref:
            np.testing.assert_array_equal(z['keys'],ref['keys'])
            x=z['counts']
            for j,name in enumerate(('left','right')):
                np.testing.assert_array_equal(x[:,:,46*j:46*(j+1)].sum(2),
                                              ref['counts'][:,:,ref['names'].tolist().index(name)])
            ids=[z['skids'].tolist().index(k) for k in skids]
            y={tuple(k):a for k,a in zip(z['keys'].tolist(),x[:,:,ids],strict=True)}
            data.append([contrast(y,m) for m in ('triangle','square')])
    result={}
    for k,v in zip(skids,np.array(data).transpose(2,1,0),strict=True):
        direction=np.sign(v[0].mean())
        support=((v*direction)>0).sum(1)
        result[k]=dict(hz=v.tolist(),support=support.tolist(),means=v.mean(1).tolist())
        print(k,result[k])
    (DEST/'motor_recall.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
