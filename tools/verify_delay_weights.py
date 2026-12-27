"""Audit restricted plasticity and the degree of residual learning in gap controls."""
from matched_delay import OUT,ix,np,json,ORDERS,graph_for
from matched_weights import compare


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    kc,mb=state['kc'],state['mbon']
    rows=[]
    for s in range(6):
        net=ctx.network(s)
        initial=net.weights[kc][:,mb].toarray()
        def read(path):
            graph=ix.restore(path,net,s)
            m=graph.weights[kc][:,mb].toarray()
            assert (graph.weights!=net.weights).nnz==np.count_nonzero(m!=initial)
            assert np.all((np.sign(m)==np.sign(initial))|(m==0))
            return m
        for o in ORDERS:
            omit=read(graph_for(s,o,'omit'))
            for g in ('A+','B+'):
                gap=read(OUT/f'{s}-{o}-{g}.olb')
                paired=read(graph_for(s,o,g))
                a=compare(initial,paired,omit)
                b=compare(initial,gap,omit)
                rows.append(dict(seed=s,order=o,group=g,paired=a['paired'],gap=b['paired'],omit=a['omitted'],
                                 changed=int(np.count_nonzero(gap!=omit)),gap_extra=b['extra'],gap_spared=b['spared']))
    (OUT/'weights.json').write_text(json.dumps(rows,indent=2))
    for key in ('paired','gap','omit','changed','gap_extra','gap_spared'):
        vals=np.array([r[key] for r in rows])
        print(key,np.median(vals),np.count_nonzero(vals))


if __name__=='__main__':
    main()
