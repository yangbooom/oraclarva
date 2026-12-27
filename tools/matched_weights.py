"""Audit shared and differential KC to MBON depression at matched recall."""
import numpy as np
from verify_matched_movement import OUT,ORDERS,graph_for,ix,json
from matched_omission import OMIT,load


def compare(initial,paired,omitted):
    a,b,c=map(np.abs,(initial,paired,omitted))
    if np.any(b>a) or np.any(c>a) or not np.isfinite([a,b,c]).all():
        raise ValueError('invalid depression')
    d,e=a-b,a-c
    return dict(paired=float(d.sum()),omitted=float(e.sum()),shared=float(np.minimum(d,e).sum()),
                extra=float(np.maximum(c-b,0).sum()),spared=float(np.maximum(b-c,0).sum()))


def audit():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    kc,mb=state['kc'],state['mbon']
    manifest=json.loads((OUT.parent/'crossed_weights98/manifest.json').read_text())
    groups={g:manifest['columns'][g] for g in ['all','i','h','j','k']}
    groups.update(app=state['app_local'],av=state['av_local'])
    rows=[]
    for s in range(6):
        load(OUT,s)
        load(OMIT,s)
        net=ctx.network(s)
        assert [net.skids[i] for i in mb]==manifest['mbon']
        assert [net.skids[i] for i in kc]==manifest['kc']
        initial=net.weights[kc][:,mb].toarray()
        for o in ORDERS:
            def read(g):
                graph=ix.restore(graph_for(s,o,g),net,s)
                m=graph.weights[kc][:,mb].toarray()
                assert (graph.weights!=net.weights).nnz==np.count_nonzero(m!=initial)
                assert np.all((np.sign(m)==np.sign(initial))|(m==0))
                return m
            omit=read('omit')
            for arm in ('A+','B+'):
                w=read(arm)
                stats={k:compare(initial[:,v],w[:,v],omit[:,v]) for k,v in groups.items()}
                rows.append(dict(seed=s,order=o,arm=arm,stats=stats))
    for arm in ('A+','B+'):
        for key in groups:
            a=[r['stats'][key] for r in rows if r['arm']==arm]
            print(arm,key,*(round(sum(v[k] for v in a),3) for k in ('paired','omitted','shared','extra','spared')),
                  sum(v['omitted']>0 for v in a))
    (OUT/'depression.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    audit()
