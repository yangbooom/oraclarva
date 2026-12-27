"""Even/odd decomposition of the original minus restored world-Y position."""
from mbe_restore import OUT, GAP, CROSS, ORDERS, A, B, np, json


def main():
    effects=np.empty((6,2,2,2,2,3))
    original=np.empty(effects.shape[:-1])
    for s in range(6):
        rows=json.loads((OUT/f'{s}.json').read_text())
        refs=json.loads((B/f'{s}.json').read_text())
        for j,o in enumerate(ORDERS):
            for e in range(2):
                row,=[r for r in rows if (r['order'],r['event'])==(o,e)]
                for i,odor in enumerate('AB'):
                    sub=('movement','movement_b')[i]
                    base=(A,B)[i] if o[e]=='A' else CROSS/sub
                    for h,k in enumerate((-1,1)):
                        tag=f'{s}-{o}-A+-{k}.npz'
                        gap=GAP/sub/f'{s}-{o}-{o[e]}+-{k}.npz'
                        restored=gap if row['reuse']=='gap' else OUT/f'{s}-{o}-{e}-{odor}-{k}.npz'
                        with np.load(base/tag) as x,np.load(restored) as y:
                            if base==B:
                                r,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,'A+',k)]
                                assert r['graph']==row['hashes'][0] and r['channels']==y['channels'].item()
                            else:
                                assert x['graph'].item()==row['hashes'][0] and x['channels'].item()==y['channels'].item()
                                assert x['gy'].item()==k*5000
                            assert y['graph'].item()==row['hashes'][2] and y['gy'].item()==k*5000
                            a,b=x['trace'],y['trace']
                        assert a.shape==b.shape==(20000,46)
                        np.testing.assert_array_equal(a[0],b[0])
                        dy=(a[:,1:39:3]-b[:,1:39:3])*1e6
                        original[s,i,j,e,h]=a[-1,1:39:3].mean()*1e6
                        effects[s,i,j,e,h]=[dy[-1].mean(),dy[-5000:].mean(),dy[-1,4:11].mean()]
    prior=np.asarray(json.loads((CROSS/'two_odors.json').read_text())['center']['panel'])
    np.testing.assert_allclose(original[...,1]-original[...,0],prior[...,0],atol=1e-8,rtol=0)
    common=effects.mean(axis=4)
    odd=(effects[:,:,:,:,1]-effects[:,:,:,:,0])/2
    np.testing.assert_allclose(common+odd,effects[:,:,:,:,1],atol=1e-9)
    np.testing.assert_allclose(common-odd,effects[:,:,:,:,0],atol=1e-9)
    c,d=common.mean((2,3)),odd.mean((2,3))
    prior=json.loads((OUT/'report.json').read_text())['movement']
    np.testing.assert_allclose(-2*(d[:,0,0]-d[:,1,0]),prior['seed'],atol=1e-8)
    for m in range(3):
        print(('center','late center','trunk')[m],'columns C_A D_A C_B D_B')
        print(np.column_stack((c[:,0,m],d[:,0,m],c[:,1,m],d[:,1,m])).round(3))
        print('mean C,D',c[:,:,m].mean(0),d[:,:,m].mean(0))
    for i in range(2):
        delta=effects[:,i,:,:,:,0]
        print('sign match / opposite / product zero',[(delta.prod(-1)*k>0).sum(axis=(1,2)) for k in (1,-1)],
              (delta.prod(-1)==0).sum(axis=(1,2)))
    np.savez_compressed(OUT/'world_bias.npz',effects=effects,common=common,odd=odd,
                        metrics=['center','last5_center','trunk'])


if __name__=='__main__':
    main()
