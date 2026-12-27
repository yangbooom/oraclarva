"""Separate the first two seconds after odor change from subsequent recall."""
from balanced_dynamic import DEST,CACHE,ix,np,A,SOURCE,ORDERS,concentrations,hashlib
from audit_movement_exposure import adaptation_drive
from score_balanced_dynamic import aligned


def main():
    with np.load(DEST/'dynamic.npz') as z:
        panel=z['panel']
        lookup={tuple(map(int,row[:-1])):row[-1] for row in z['index']}
        app,av=z['app'],z['av']
    onset=np.empty((6,2,4),int)
    terms=np.zeros((6,2,5,2,4,2,3))
    for s,i,h in np.ndindex(6,2,4):
        j,d=divmod(h,2)
        k=2*j-1
        width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
        with np.load((A,SOURCE)[d]/f'{s}-{ORDERS[i]}-omit-{k}.npz') as z:
            c=concentrations(z['trace'],k,width)
        ticks=np.flatnonzero((np.abs(adaptation_drive(c))>1e-12).any(1))
        start=int(ticks[0]) if ticks.size else 20000
        onset[s,i,h]=start
        for g,a in np.ndindex(5,2):
            key=s,i,g,a
            with np.load(CACHE/(lookup[key+(h,)]+'.npz')) as z:
                assert str(z['history'])==hashlib.sha256(c.tobytes()).hexdigest()
                x=z['events']
            with np.load(CACHE/(lookup[key+(4,)]+'.npz')) as z:
                blank=z['events']
            np.testing.assert_array_equal(x[:start],blank[:start])
            for w,window in enumerate((slice(start,start+2000),slice(start+2000,None))):
                v=(x[window].astype(np.int64)-blank[window]).sum(0)
                terms[s,i,g,a,h,w]=v[7+app].mean()-v[7+av].mean(),v[4],v[3]
    np.testing.assert_allclose(terms.sum(-2),panel[...,:4,:3]-panel[...,4:5,:3],atol=1e-10)
    avg=terms[:,:,1:].mean((1,4)).reshape(6,2,2,2,2,3)
    y=(avg[:,:,0]-avg[:,:,1])*np.array([[1,-1],[-1,1]])[...,None,None]
    np.testing.assert_allclose(y.sum(-2),aligned(panel,False)[...,:3],atol=1e-10)
    print('missing',np.sum(onset==20000),'truncated',np.sum((onset>18000)&(onset<20000)))
    for w in range(2):
        v=y[...,w,0]
        print(w,v.mean(0),(v>0).all(2).sum(0),(v>0).all((1,2)).sum(),v[:,0,0])
    np.savez_compressed(DEST/'onset.npz',terms=terms,onset=onset,aligned=y)


if __name__=='__main__':
    main()
