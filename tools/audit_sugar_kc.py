"""Explain absent valence contrasts by presynaptic support and target coverage."""
from sugar_kc import OUT,GAP,ix,np,json,ORDERS,graph_for,project


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    kc,mb=st['kc'],st['mbon']
    cols=np.union1d(st['app_local'],st['av_local'])
    rows=[]
    for s in range(6):
        net=ctx.network(s)
        with np.load(OUT/f'kc{s}.npz') as z:
            np.testing.assert_array_equal(z['kc'],kc)
            np.testing.assert_array_equal(z['mb'],mb)
            spikes=z['spikes']
            panel=z['panel']
        def w(path):
            return ix.restore(path,net,s).weights[kc][:,mb].toarray()
        for arm,g in enumerate(('A+','B+')):
            changes=[]
            for j,o in enumerate(ORDERS):
                for e in range(2):
                    path=graph_for(s,o,g) if o[e]==g[0] else OUT/f'{s}-{o}-{g}.olb'
                    dw=w(path)-w(GAP/f'{s}-{o}-{o[e]}+.olb')
                    changes.append(dw)
                    for m in range(2):
                        d=spikes[m,arm]-spikes[m,1-arm]
                        expected=project(d,dw,st['app_local'],st['av_local'])
                        np.testing.assert_allclose(expected,panel[m,j,e,arm,arm]-panel[m,j,e,arm,1-arm],atol=1e-9)
            changed=(np.array(changes)!=0).any(0)
            targets=[net.skids[mb[i]] for i in np.flatnonzero(changed.any(0))]
            for m in range(2):
                diff=spikes[m,arm]!=spikes[m,1-arm]
                row=dict(seed=s,arm=g,mode=m,targets=targets,distinct=int(diff.sum()),changed=int(changed.sum()),
                         covered=int(changed[:,cols].sum()),active=int(changed[diff].sum()),
                         used=int(changed[diff][:,cols].sum()))
                rows.append(row)
                if m==0: print(row)
    (OUT/'kc_coverage.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
