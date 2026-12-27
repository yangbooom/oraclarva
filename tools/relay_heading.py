"""Check whether the recall ablation alters first heading or later reorientation."""
from check_relay_movement import DEST,ix,np,json
from audit_first_heading import classify
from collections import Counter


def compare():
    rows=[]
    for s in range(6):
        for r in json.loads((DEST/f'{s}.json').read_text()):
            l,g,k=r['slot'],r['group'],r['sign']
            root=(ix.FIRST,ix.SECOND)[l-1]
            with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
                a=classify(z['trace'],k)
            with np.load(DEST/f'{s}-{l}-{g}-{k}.npz') as z:
                b=classify(z['trace'],k)
            assert (a['y_um'],b['y_um'])==(r['original']['center'],r['restored']['center'])
            rows.append(dict(seed=s,slot=l,group=g,sign=k,original=a,cut=b,
                             delta=k*(b['y_um']-a['y_um'])*(1 if g=='B+' else -1)))
    assert len({(r['seed'],r['slot'],r['group'],r['sign']) for r in rows})==48
    return rows


if __name__=='__main__':
    rows=compare()
    for g in ('B+','A+'):
        subset=[r for r in rows if r['group']==g]
        for key in ('first5','center'):
            print(g,key,Counter((r['original'][key],r['cut'][key]) for r in subset))
        for arm in ('original','cut'):
            print(g,arm,Counter((r[arm]['first5'],r[arm]['center']) for r in subset))
    for key in ('first5','center'):
        for change in (True,False):
            x=[r['delta'] for r in rows if (r['original'][key]!=r['cut'][key])==change]
            print(key,change,len(x),sum(x)/12)
    (DEST/'heading.json').write_text(json.dumps(rows,indent=2))
