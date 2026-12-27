"""Per-cell paired timing variation and first aggregate forward mismatch."""
from forward_cells import DEST,CANDIDATES,np,product
import json


def main():
    layout=None
    diff=[]
    first=[]
    for s,o,k,d,a in product(range(6),('AB','BA'),(-1,1),'AB','AB'):
        xs=[]
        for g in ('omit','A+','B+'):
            with np.load(DEST/'forward_cells'/f'{s}-{o}-{k}-{g}-{a}-{d}.npz') as z:
                if layout is None:
                    layout=z['ids']
                np.testing.assert_array_equal(z['ids'],layout)
                xs.append(z['cells'].astype(np.int32))
        for x in xs[1:]:
            delta=x-xs[0]
            ticks=np.flatnonzero(delta.sum(1))
            first.append(np.abs(delta[ticks[0]]) if len(ticks) else np.zeros(29,dtype=int))
            diff.append(np.abs(delta).sum(0))
    first=np.stack(first)
    diff=np.stack(diff)
    selected=np.isin(layout,CANDIDATES)
    for q in (selected,~selected):
        print('first',first[:,q].any(1).sum(),'total',diff[:,q].sum())
    print('no change',(~first.any(1)).sum(),'multiple',(first.sum(1)>1).sum())
    report=[dict(index=int(i),candidate=bool(c),first=int(f),changes=int(n))
            for i,c,f,n in zip(layout,selected,first.sum(0),diff.sum(0))]
    print(sorted(report,key=lambda r:-r['first'])[:5])
    (DEST/'cell_activity.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
