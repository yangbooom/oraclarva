"""When does the fixed-history detector contrast precede actual motion?"""
from matched_odor_cross import DEST, A, SOURCE, ORDERS, np, json
from collections import Counter
from itertools import product


def first(mask):
    indices=np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else len(mask)


def order(a,b,ea,eb):
    motion=first((a[:,:39]!=b[:,:39]).any(1))
    cast=first((ea[:,5:7]!=eb[:,5:7]).any(1))
    live=first(a[:,45]!=b[:,45])
    np.testing.assert_array_equal(eb[:,5:7].any(1),b[:,45])
    np.testing.assert_array_equal(ea[:motion,5:7].any(1),a[:motion,45])
    if motion==cast==len(a): label='neither'
    elif cast==motion: label='same_tick'
    elif cast<motion: label='cast_first'
    elif cast==len(a): label='no_cast_difference'
    else: label='motion_first'
    return label,motion,cast,live


def main():
    rows=[]
    for s,o,k,d,g in product(range(6),ORDERS,(-1,1),'AB',('A+','B+')):
        def read(arm):
            with np.load((A if d=='A' else SOURCE)/f'{s}-{o}-{arm}-{k}.npz') as z:
                x=z['trace']
            with np.load(DEST/f'{s}-{o}-{k}-{arm}-{d}-{d}.npz') as z:
                return x,z['events'],str(z['history'])
        a,ea,h=read(g)
        b,eb,hb=read('omit')
        assert h==hb
        label,motion,cast,live=order(a,b,ea,eb)
        dy=float((a[-1,1:39:3]-b[-1,1:39:3]).mean()*1e6*k)
        rows.append(dict(seed=s,order=o,k=k,odor=d,arm=g,label=label,motion=motion,
                         cast=cast,live=live,aligned=dy))
    print(Counter(r['label'] for r in rows))
    for g in ('A+','B+'):
        total=np.zeros(6)
        for label in sorted({r['label'] for r in rows}):
            v=np.zeros(6)
            for r in rows:
                if r['arm']==g and r['label']==label:
                    v[r['seed']]+=r['aligned']*(1 if r['odor']==g[0] else -1)/2
            total+=v
            print(g,label,round(v.mean(),3))
        print(g,total.round(2),total.mean())
    (DEST/'motion_order.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
