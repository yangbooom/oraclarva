"""Post-cast receptor opportunity in archived j1 self histories, no neural replay."""
from mbe_restore import OUT, A, B, GAP, CROSS, ORDERS, ix, np, json
from audit_movement_exposure import concentrations


def measure(c,x,events,k):
    np.testing.assert_array_equal(events[:,5:7].any(axis=1),x[:,45])
    casts=np.flatnonzero(x[:,45])
    if not casts.size:
        return dict(status='absent')
    t=int(casts[0])
    if t+1000>=len(c):
        return dict(status='censored',tick=t)
    post=c[t+1:t+1001]
    sat=((post==0)|(post==1)).sum(axis=1)
    both=int((sat==2).sum())
    high=int((post==1).all(axis=1).sum())
    low=int((post==0).all(axis=1).sum())
    assert high+low==both
    avg=post.mean(axis=1)
    dy=float((x[t+999,1]-x[t-1,1])*1e6)
    assert t>0
    return dict(status='complete',tick=t,before=float(c[t].mean()),end=float(avg[-1]),
                delta=float(avg[-1]-c[t].mean()),span=float(np.ptp(np.r_[c[t].mean(),avg])),
                head_y=dy,oriented=k*dy,high=high,low=low,both=both,one=int((sat==1).sum()),
                free=int((sat==0).sum()),second=bool((casts[1:]<=t+999).any()))


def main():
    rows=[]
    for s in range(6):
        width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
        logs=json.loads((OUT/f'{s}.json').read_text())
        for o in ORDERS:
            for e,i,k,source in np.ndindex(2,2,2,2):
                odor='AB'[i]
                k=2*k-1
                sub=('movement','movement_b')[i]
                tag=f'{s}-{o}-{e}-{odor}-{k}'
                r,=[r for r in logs if (r['order'],r['event'])==(o,e)]
                if source:
                    path=GAP/sub/f'{s}-{o}-{o[e]}+-{k}.npz' if r['reuse']=='gap' else OUT/f'{tag}.npz'
                else:
                    path=((A,B)[i] if o[e]=='A' else CROSS/sub)/f'{s}-{o}-A+-{k}.npz'
                with np.load(OUT/'panel'/f'{tag}-{source}.npz') as z,np.load(path) as a:
                    x=a['trace']
                    c=z['concentration']
                    np.testing.assert_array_equal(c,concentrations(x,k,width))
                    row=measure(c,x,z['events'][:,source],k)
                rows.append(dict(seed=s,order=o,event=e,odor=odor,sign=k,source=source,**row))
        subrows=[r for r in rows if r['seed']==s and r['status']=='complete']
        print(s,len(subrows),'no cast',sum(r['seed']==s and r['status']=='absent' for r in rows))
        if subrows:
            print('toward/up/flat',*[sum(r[key]>0 for r in subrows) for key in ('oriented','delta')],
                  sum(r['delta']==0 for r in subrows),'secondary',sum(r['second'] for r in subrows))
            print('mean', {key:round(np.mean([r[key] for r in subrows]),4) for key in
                         ('before','delta','span','high','low','both','one','free','oriented')})
            print('ranges',[(key,min(r[key] for r in subrows),max(r[key] for r in subrows))
                           for key in ('tick','delta','both')])
    assert len(rows)==192
    (OUT/'first_cast_exposure.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
