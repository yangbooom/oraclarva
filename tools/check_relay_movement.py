"""Independent verification of both training orders and all four deleted edges."""
import json
import numpy as np
from hjk_movement import ix,components,first
from relay_cross import ablate

DEST=ix.DEST.parent/'relay_movement98'


def contrast(values):
    def mirror(s,l,g):
        return values[s,l,g,1]-values[s,l,g,-1]
    return np.array([[mirror(s,3-l,'B+')-mirror(s,l,'A+') for l in (1,2)] for s in range(6)])


def verify():
    import tempfile
    from pathlib import Path
    from dataclasses import replace
    _,ctx,_=ix.base.d.load_reference()
    baseline,cut={},{}
    with tempfile.TemporaryDirectory() as d:
        target=Path(d)/'test.olb'
        for s in range(6):
            rows=json.loads((DEST/f'{s}.json').read_text())
            assert len(rows)==8
            net=ctx.network(s)
            for r in rows:
                l,g,k=r['slot'],r['group'],r['sign']
                key=s,l,g,k
                assert r['seed']==s and key not in baseline
                orig=ix.restore(ix.GRAPHS/f'{s}-{l}-{g}.olb',net,s)
                w,n=ablate(orig.weights,ctx.groups['dVNC_to_A8_A9'])
                assert n==r['changed']==4
                ix.base.export_graph(target,replace(orig,weights=w),ctx.background_hz,ctx.background_mv,s)
                assert ix.base.digest(target)==r['graph']
                root=(ix.FIRST,ix.SECOND)[l-1]
                with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
                    a=z['trace']
                with np.load(DEST/f'{s}-{l}-{g}-{k}.npz') as z:
                    b=z['trace']
                assert a.shape==b.shape==(20000,46)
                assert first((a[:,:39]!=b[:,:39]).any(1))==r['first_ms']
                assert components(a)==r['original'] and components(b)==r['restored']
                baseline[key]=r['original']['center']
                cut[key]=r['restored']['center']
    scores=json.loads((DEST/'report.json').read_text())['scores']['center']
    a,b=contrast(baseline),contrast(cut)
    for name,v in [('original',a),('cut',b)]:
        np.testing.assert_allclose(v.mean(1),scores[name],atol=1e-9,rtol=0)
        print(name,v.round(2),v.mean(0).round(2))
    print('cut minus original',(b-a).mean(0),((b-a)>0).sum(0))
    (DEST/'orders.json').write_text(json.dumps(dict(original=a.tolist(),cut=b.tolist()),indent=2))


if __name__=='__main__':
    verify()
