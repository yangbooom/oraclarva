"""Readout of KC activity enriched among synapses depressed relative to omission."""
import json
from sugar_kc import OUT,ix,np,ORDERS,graph_for


def enrich(spikes,weights,omitted):
    mass=np.maximum(np.abs(omitted)-np.abs(weights),0).sum(1)
    if not mass.sum():
        return np.full(len(spikes),np.nan)
    diff=spikes[:,0].astype(float)-spikes[:,1]
    return diff@(mass/mass.sum())-diff.mean(1)


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    kc,mb=st['kc'],st['mbon']
    meta=json.loads((OUT.parent/'crossed_weights98/manifest.json').read_text())
    groups={'all':meta['columns']['all'],'j':meta['columns']['j'],
            'app':st['app_local'],'av':st['av_local']}
    scores=[]
    for s in range(6):
        net=ctx.network(s)
        assert [net.skids[i] for i in mb]==meta['mbon']
        with np.load(OUT/f'kc{s}.npz') as z:
            np.testing.assert_array_equal(z['kc'],kc)
            np.testing.assert_array_equal(z['mb'],mb)
            spikes=z['spikes']
        def matrix(o,g):
            return ix.restore(graph_for(s,o,g),net,s).weights[kc][:,mb].toarray()
        rows=[]
        for o in ORDERS:
            omitted=matrix(o,'omit')
            arm=[]
            for sign,g in [(1,'A+'),(-1,'B+')]:
                weights=matrix(o,g)
                arm.append([enrich(spikes[:,::sign],weights[:,cols],omitted[:,cols])
                            for cols in groups.values()])
            rows.append(arm)
        scores.append(rows)
    x=np.array(scores)
    assert x.shape==(6,2,2,4,2)
    print('missing',np.isnan(x).sum((0,1)))
    print(list(groups))
    print('positive',(x.mean(1)>0).sum(0))
    print('joint',(x.mean(1)>0).all(1).sum(0))


if __name__=='__main__':
    main()
