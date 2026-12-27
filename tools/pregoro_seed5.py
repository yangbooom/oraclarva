"""Recover the exact afferent history leading into the first missing seed 5 wave."""
from audit_movement_exposure import DEST,ROOT,np,concentrations
from hashlib import sha256

p=DEST.parent/'matched_odor_cross98'
width=float((ROOT/'data/local/research98/seed5/body.params').read_text().split()[21])/1000
for g in ('A+','B+','omit'):
    for k in (-1,1):
        name=f'5-AB-{g}-{k}.npz'
        stem=f'5-AB-{k}-{g}-A-A.npz'
        with np.load(DEST.parent/'matched_a98'/name) as a,np.load(p/'pair_cut'/('A-'+name)) as b:
            orig=a['trace']
            cut=b['trace']
            assert a['graph']==b['graph']
        with np.load(p/'forward_cells'/stem) as z,np.load(p/stem) as r:
            v=z['cells']
            ids=z['ids']
            events=r['events']
            with np.load(DEST.parent/'matched_a98'/f'5-AB-omit-{k}.npz') as donor:
                ref=concentrations(donor['trace'],k,width)
            assert sha256(ref.tobytes()).hexdigest()==r['history'].item()
            n=20000
            for x in (orig,cut):
                c=concentrations(x[:,:46],k,width)
                diff=np.flatnonzero((c!=ref).any(1))
                n=min(n,int(diff[0]) if diff.size else 20000)
            print('exact prefix',n,'peak',abs(c-ref).max())
        keep=~np.isin(ids,[234,326])
        np.testing.assert_array_equal(v.sum(1),events[:,3])
        np.testing.assert_array_equal(v[:n,keep].sum(1),cut[:n,49])
        np.testing.assert_array_equal(events[:n,[0,1,2,4,5,6]],cut[:n,[46,47,48,50,51,52]])
        w=np.flatnonzero(orig[:,44]!=cut[:,44])[0]
        assert w==9812 and n>w and v[w-5,ids==326].item()==1
        assert not v[w-239:w+1,ids==234].any()
        assert not v[w-239:w-5,ids==326].any() and not v[w-4:w+1,ids==326].any()
        assert not np.any(orig[:w,39:46]!=cut[:w,39:46])
        print(g,k,w,np.flatnonzero((orig[:,:39]!=cut[:,:39]).any(1))[0],np.flatnonzero(orig[:,44]),np.flatnonzero(cut[:,44]))
        for j in (234,326):
            u=np.flatnonzero(v[:,ids==j].ravel())
            print(j,u[u<=w][-3:],len(u[u<=w]))
        if g=='A+' and k==-1:
            for i in (3247,9812):
                print(i,[(int(t+i-10),int(ids[j])) for t,j in np.argwhere(v[i-10:i+1])])
