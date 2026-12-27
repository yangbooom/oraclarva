"""Align paired vs gap sensory-history endpoint changes to saved motor events."""
from score_sugar_b import read, A, SOURCE, OUT, GAP, ORDERS, np, json, trains


def first(x):
    times=np.flatnonzero(x)
    return int(times[0]) if times.size else None


def compare(x,y):
    np.testing.assert_array_equal(x[0],y[0])
    changes=(x!=y)
    p=(x[:,:39]-y[:,:39]).reshape(-1,13,3)[:,:,:2]*1e6
    result=dict(xyz=first(changes[:,:39].any(1)),casts=first(changes[:,45]),
                a1_5=first(changes[:,39:44].any(1)),a6=first(changes[:,44]),
                waves=[len(trains(v)) for v in (x,y)],
                ticks=[np.flatnonzero(v[:,45]).tolist() for v in (x,y)])
    for key,part in [('front',p[:,:4]),('center',p),('trunk',p[:,4:11]),('rear',p[:,10:])]:
        delta=part.mean(1)
        result[key]=first(np.linalg.norm(delta,axis=1)>1.)
        result[key+'_y']=float(delta[-1,1])
    return result


def main():
    rows=[]
    for s in (2,4,5):
        refs=read(s)
        for i,(odor,original,sub) in enumerate((('A',A,'movement'),('B',SOURCE,'movement_b'))):
            group=[]
            for j,o in enumerate(ORDERS):
                for e in (0,1):
                    for k in (-1,1):
                        base=original if o[e]=='A' else OUT/sub
                        with np.load(base/f'{s}-{o}-A+-{k}.npz') as a,np.load(GAP/sub/f'{s}-{o}-{o[e]}+-{k}.npz') as gap:
                            r=compare(a['trace'],gap['trace'])
                        value=refs[i,j,e,0,k]['center']-refs[i,j,e,2,k]['center']
                        np.testing.assert_allclose(r['center_y'],value,atol=1e-8)
                        group.append(dict(seed=s,odor=odor,order=o,slot=e+1,sign=k,**r))
            rows.extend(group)
            print(s,odor,'mirror',round(sum(r['center_y']*r['sign'] for r in group)/4,3))
            for r in group:
                print(*[r[k] for k in ('order','slot','sign','casts','a6','a1_5','xyz','front','center','trunk','rear','waves')],round(r['center_y'],2))
    (OUT/'a_plus_times.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
