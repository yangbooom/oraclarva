"""Compare terminal posterior orientation and center motion in both complete panels."""
from matched_pregoro_loop import OUT,A,SOURCE,ORDERS,GROUPS,np,json,product,paired,contrasts

NAMES=('center_um','posterior_um','offset_um','axis_y')


def metrics(x):
    if len(x)!=20000 or x.shape[1] not in (46,53):
        raise ValueError('expected full 20 s trace')
    xy=x[-5000:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    axis=xy[:,9]-xy[:,12]
    norm=np.linalg.norm(axis,axis=1)
    if not np.isfinite(xy).all() or (norm<1e-9).any():
        raise ValueError('invalid posterior axis')
    y=xy[:,:,1]
    center=y.mean(1)
    rear=y[:,9:].mean(1)
    data=np.stack([center,rear,center-rear,axis[:,1]/norm],axis=1)
    return np.stack([data[-1],data.mean(0)])


def summarize(values):
    report={}
    for i,window in enumerate(('end','last5')):
        results={}
        for j,metric in enumerate(NAMES):
            panels=[paired({k:v[i,j] for k,v in values[a].items()}) for a in 'AB']
            results[metric]=contrasts(*panels)
        for group in ('A','B','sum'):
            c,r,h,_=[np.array(results[name][group]['seed']) for name in NAMES]
            np.testing.assert_allclose(c,r+h,atol=1e-8,rtol=0)
        report[window]=results
    return report


def main():
    reports={}
    for mode in ('original','cut'):
        values={'A':{},'B':{}}
        for a,s,o,g,k in product('AB',range(6),ORDERS,GROUPS,(-1,1)):
            name=f'{s}-{o}-{g}-{k}.npz'
            path=OUT/f'{a}-{name}' if mode=='cut' else (A if a=='A' else SOURCE)/name
            with np.load(path) as z:
                values[a][s,o,g,k]=metrics(z['trace'])
        r=reports[mode]=summarize(values)
        original=json.loads(((OUT if mode=='cut' else A)/'report.json').read_text())
        ref=original['0' if mode=='cut' else 'center']
        for g in ('A','B'):
            np.testing.assert_allclose(r['end']['center_um'][g]['seed'],ref[g]['seed'],atol=1e-8,rtol=0)
        for w,rows in r.items():
            for n,v in rows.items():
                print(mode,w,n,round(v['A']['mean'],4),round(v['B']['mean'],4),v['joint'])
    (OUT/'heading.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
