"""Separate training order from path order for each prespecified source."""
from j1_relays import DEST,OUT,ORDERS,PAIRS,np,json,paths,ix,hashlib

NAMES=('j1','PDM','n1','f1','BI','BH','forward','MDN','cast')


def summarize(v):
    # seed, trained order, path order, trajectory source
    if v.shape!=(6,2,2,2) or not np.isfinite(v).all():
        raise ValueError('incomplete order cross')
    train=v[:,1]-v[:,0]
    path=v[:,:,1]-v[:,:,0]
    diagonal=v[:,1,1]-v[:,0,0]
    np.testing.assert_allclose(diagonal,(train+path).mean(1),atol=1e-10,rtol=0)
    n=int((train<0).all((1,2)).sum())
    return dict(cells=v.mean((0,3)).tolist(),train=train.mean((1,2)).tolist(),
                path=path.mean((1,2)).tolist(),negative=n,positive=int((train>0).all((1,2)).sum()),
                supported=bool(n>=5 and train.mean()<0))


def counts(x):
    a=x.sum(0,dtype=np.int64)
    return np.stack((a[:,7:9].sum(1),a[:,4],*(a[:,j:j+2].sum(1) for j in (9,11,13,15)),
                     a[:,3],a[:,2],a[:,5:7].sum(1)),axis=1)


def main():
    root=DEST/'cross'
    data=np.zeros((6,2,2,2,2,2,2,2,len(NAMES)))
    for s,h,e,i,k,r in np.ndindex(6,2,2,2,2,2):
        tag=f'{s}-{ORDERS[h]}-{e}-{"AB"[i]}-{2*k-1}-{r}.npz'
        with np.load(OUT/'panel'/tag) as orig,np.load(DEST/tag) as rel,np.load(root/tag) as cross:
            np.testing.assert_array_equal(rel['ids'],PAIRS)
            np.testing.assert_array_equal(cross['ids'],PAIRS)
            assert hashlib.sha256(orig['concentration'].tobytes()).hexdigest()==cross['concentration_hash'].item()
            np.testing.assert_array_equal(cross['graphs'],[ix.base.digest(p) for p in paths(s,ORDERS[1-h],e)[::2]])
            old=np.concatenate((orig['events'],rel['events']),axis=2)
            new=cross['events']
            assert new.shape==old.shape==(20000,2,19)
            np.testing.assert_array_equal(new[:-1,:,17:].sum(2),new[1:,:,4])
            data[s,h,h,e,i,k,r]=counts(old)
            data[s,1-h,h,e,i,k,r]=counts(new)
    diff=data[:,:,:,:,:,:,:,0]-data[:,:,:,:,:,:,:,1]
    v=(diff[:,:,:,:,0]-diff[:,:,:,:,1]).mean((3,4))
    report={}
    for j,name in enumerate(NAMES):
        d=summarize(v[...,j])
        report[name]=d
        print(name,np.round(d['cells'],2).tolist(),round(np.mean(d['train']),3),
              round(np.mean(d['path']),3),d['negative'],d['positive'])
    np.savez_compressed(root/'panel_counts.npz',counts=data,names=NAMES)
    (root/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
