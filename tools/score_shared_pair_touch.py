"""Touch measurements for posterior relay controls."""
from shared_pair_touch import DEST,REF,np,json,measure


def score(x,y):
    assert y.shape==(40000,344) and np.isin(y,[0,1]).all()
    np.testing.assert_array_equal(x[:,39:45],y[:,13:19])
    m=measure(x)
    a,b=m['backup_um'],m['resume_um']
    return dict(backup=a,resume=b,retreat=a< -20,success=a< -20 and b>20,
                mdn=int(y[12000:,2].sum()),a18b=y[12000:,25:31].sum(0).tolist(),
                recovery=int(y[12000:,11].sum()),relay=int(y[12000:,43].sum()),
                a5=int(y[22000:37000,17].sum()))


def main(dest=DEST):
    rows=[]
    for s in range(6):
        with np.load(REF/f'{s}_original.npz') as z:
            x0,y0=z['trace'],z['events']
        onset=np.flatnonzero(y0[:,2])
        end=int(onset[0])+1 if onset.size else 40000
        record=dict(seed=s,original=score(x0,y0))
        for m in ('split','shared'):
            with np.load(dest/f'{s}-{m}.npz') as z:
                x,y=z['trace'],z['events']
            np.testing.assert_array_equal(x[:end],x0[:end])
            np.testing.assert_array_equal(y[:end],y0[:end])
            if m=='shared':
                assert not y[:,3].any()
            record[m]=score(x,y)
        rows.append(record)
    totals={}
    for m in ('original','split','shared'):
        totals[m]={key:sum(int(r[m][key]) for r in rows) for key in ('retreat','success','recovery','mdn')}
        print(m,totals[m],[(round(r[m]['backup'],1),round(r[m]['resume'],1)) for r in rows])
    supported=all(totals['shared']['success']>totals[m]['success'] for m in ('original','split')) and totals['shared']['retreat']>=totals['original']['retreat']
    print('supported',supported)
    (dest/'report.json').write_text(json.dumps(dict(rows=rows,totals=totals,supported=supported),indent=2))


if __name__=='__main__':
    main()
