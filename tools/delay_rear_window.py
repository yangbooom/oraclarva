"""Endpoint sensitivity of the A field timing contrast in archived movement data."""
from delay_movement import A, DEST, OUT, ORDERS, np, json

REGIONS={'center':slice(0,13),'front':slice(0,4),'trunk':slice(4,11),
         'rear':slice(10,13),'tail':slice(12,13)}


def load():
    data=np.zeros((6,2,2,2,5000,13))
    for s in range(6):
        logs=json.loads((OUT/f'{s}.json').read_text())
        for j,o in enumerate(ORDERS):
            for i,g in enumerate(('A+','B+')):
                r,=[v for v in logs if (v['order'],v['group'])==(o,g)]
                for k in (-1,1):
                    name=f'{s}-{o}-{g}-{k}.npz'
                    with np.load(A/name) as p,np.load(DEST/name) as q:
                        assert p['channels'].item()==q['channels'].item()
                        for h,z in enumerate((p,q)):
                            assert z['gy'].item()==5000*k and z['graph'].item()==r[('paired','graph')[h]]
                            x=z['trace']
                            assert x.shape==(20000,46) and np.isfinite(x).all()
                            if not h:
                                first=x[0]
                            else:
                                np.testing.assert_array_equal(first,x[0])
                            data[s,j,i,h]+=k*x[-5000:,1:39:3]*1e6
    return data


def summarize(x):
    y=x.mean(1)
    end=y[:,-1]
    avg=y.mean(1)
    return dict(end=end.tolist(),avg=avg.tolist(),positive_ms=(y>0).sum(1).tolist(),
                negative_ms=(y<0).sum(1).tolist(),positive_orders=(x.mean(-1)>0).all(1).tolist(),
                order_means=x.mean(axis=(0,2)).tolist(),minimum=y.min(1).tolist(),maximum=y.max(1).tolist())


def main():
    panel=load()
    reference=json.loads((OUT/'report.json').read_text())
    output={}
    for name,region in REGIONS.items():
        z=panel[...,region].mean(-1)
        a,b=(z[:,:,i,0]-z[:,:,i,1] for i in range(2))
        raw=z[:,:,0,0]-z[:,:,1,0]
        np.testing.assert_allclose(a-b,raw-(z[:,:,0,1]-z[:,:,1,1]),atol=1e-9)
        output[name]={}
        for key,x in [('paired',raw),('A',a),('B',b),('timing',a-b)]:
            if name in ('center','trunk','tail'):
                np.testing.assert_allclose(x[:,:,-1],reference[name][key]['orders'],atol=1e-9,rtol=0)
            r=output[name][key]=summarize(x)
            print(name,key,'end/avg',np.round([np.mean(r['end']),np.mean(r['avg'])],3),
                  'avg pos,neg',sum(v>0 for v in r['avg']),sum(v<0 for v in r['avg']),
                  'stable+/-',r['positive_ms'].count(5000),r['negative_ms'].count(5000))
            if key=='timing':
                print('end',np.round(r['end'],3),'avg',np.round(r['avg'],3),'pos ms',r['positive_ms'],
                      'orders',np.round(r['order_means'],2))
    (OUT/'rear_window.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
