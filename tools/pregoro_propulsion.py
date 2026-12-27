"""Separate travel and heading in complete matched Pre-goro3 strata."""
from matched_pregoro_loop import OUT,A,SOURCE,ORDERS,GROUPS,np,json,product
from matched_propulsion import travel,difference

FIELDS=('a6','waves','length','size','angle','back','side','center')


def summarize(rows):
    expected=set(product(range(6),(-1,1)))
    if set(rows)!=expected:
        raise ValueError('expected both gradients for all six seeds')
    seed=np.array([[np.mean([rows[s,k][f] for k in (-1,1)]) for f in FIELDS] for s in range(6)])
    np.testing.assert_allclose(seed[:,3:7].sum(1),seed[:,7],rtol=0,atol=1e-8)
    return dict(seed=seed.tolist(),mean=seed.mean(0).tolist(),
                negative=(seed<0).sum(0).tolist())


def main():
    report={}
    print(*FIELDS)
    for odor,o,g in product('AB',ORDERS,GROUPS):
        names={(s,k):f'{s}-{o}-{g}-{k}.npz' for s,k in product(range(6),(-1,1))}
        if not all((OUT/f'{odor}-{name}').is_file() for name in names.values()):
            continue
        rows={}
        for key,name in names.items():
            with np.load(OUT/f'{odor}-{name}') as cut,np.load((A if odor=='A' else SOURCE)/name) as ref:
                x,y=cut['trace'][:,:46],ref['trace']
                assert x.shape==y.shape==(20000,46)
                k=key[1]
                row=difference(travel(x,k),travel(y,k))
                row['a6']=float(x[:,44].sum()-y[:,44].sum())
                rows[key]=row
        label=f'{odor}-{o}-{g}'
        report[label]=summarize(rows)
        print(label,np.round(report[label]['mean'],2))
    (OUT/'propulsion.json').write_text(json.dumps(dict(fields=FIELDS,strata=report),indent=2))


if __name__=='__main__':
    main()
