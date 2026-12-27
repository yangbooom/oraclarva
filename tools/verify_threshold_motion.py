"""Rebuild all acquisition graph hashes and compare paired and disabled recall."""
from threshold_motion import MOTION,DEST,ORDERS,ix,A,SOURCE,np,json,assess
from verify_retention_motion import projection,DATA,ROOT,TRAIN,sha256


def verify():
    meta=json.loads((ROOT/'crossed_weights98/manifest.json').read_text())
    cells=json.loads((DATA/'compiled/l1em_connectome_v0.json').read_text())['neurons']
    ids={k:i for i,k in enumerate(sorted((n['skid'] for n in cells if n['winding_2023']),key=int))}
    kc,mb=([ids[k] for k in meta[g]] for g in ('kc','mbon'))
    x=np.full((6,2,2,2,2,2),np.nan)
    off=ix.FIRST/'intact/learning_off'
    for s in range(6):
        info=json.loads((off/f'{s}.json').read_text())
        assert info['changed_weights']=={'A+':0,'B+':0}
        assert len({t['graph'] for t in info['trials']})==1
        for odor in 'AB':
            for k in (-1,1):
                with np.load(off/f'seed{s}/A+{odor}_{k}.npz') as left,np.load(off/f'seed{s}/B+{odor}_{k}.npz') as right:
                    np.testing.assert_array_equal(left['trace'],right['trace'])
        logs=json.loads((SOURCE/f'{s}.json').read_text())
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            raw=(TRAIN/f'{s}-{o.index(g[0])+1}-{g}.olb').read_bytes()
            rebuild=projection(raw,kc,mb)
            with np.load(DEST/f'{s}-{o}-{g}.npz') as z:
                h=rebuild(z['trained'])
                np.testing.assert_array_equal(z['trained'],z['retained'])
                np.testing.assert_array_equal(z['trained'],z['rest'])
            for a,j in np.ndindex(2,2):
                k=2*j-1
                log,=[r for r in logs if (r['order'],r['arm'],r['sign'])==(o,g,k)]
                assert log['graph']==sha256(raw).hexdigest()
                with np.load((A if not a else SOURCE)/f'{s}-{o}-{g}-{k}.npz') as src, np.load(
                        MOTION/f'{s}-{i}-{b}-{a}-{j}.npz') as trial:
                    assert str(trial['graph'])==h and trial['gy']==k*5000
                    assert str(trial['channels'])==(str(src['channels']) if not a else log['channels'])
                    x[s,i,b,a,j]=[z['trace'][-1,1:39:3].mean()*1e6 for z in (src,trial)]
    with np.load(MOTION/'panel.npz') as z:
        np.testing.assert_allclose(x,z['center'],rtol=0,atol=1e-9)
    scores=json.loads((MOTION/'score.json').read_text())
    for j,key in enumerate(('8','6')):
        r=assess(x[...,j])
        np.testing.assert_allclose(r['seed'],scores[key]['seed'],atol=1e-9,rtol=0)
        print(key,r['seed'],r['positive'],r['both'])


if __name__=='__main__':
    verify()
