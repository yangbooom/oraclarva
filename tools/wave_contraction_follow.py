"""Check stored A5-to-A1 spike sequences against shared-window segment troughs."""
from wave_follow import DEST, d, np, json, trace, summarize, angle, arc_point, trains


def match(lengths, path, window):
    lo, hi = (path[0]+9)//10, (path[-1]+window)//10
    if hi >= len(lengths):
        return dict(path=path,status='censored')
    # All five segments compete in one common interval to avoid imposing order.
    idx = lo+np.argmin(lengths[lo:hi+1],axis=0)
    before = (np.array(path)-1)//10
    drop = lengths[before,np.arange(5)]-lengths[idx,np.arange(5)]
    lag = idx*10-np.array(path)
    valid = (idx>lo)&(idx<hi)&(lag>=0)&(lag<=window)&(drop>0)
    ordered = bool((np.diff(idx)>0).all())
    return dict(path=path,status='ok' if valid.all() and ordered else 'unconfirmed',
                trough=(idx*10).tolist(),lag=lag.tolist(),drop_um=drop.tolist(),ordered=ordered,
                valid=valid.tolist(),within_band=bool(((np.diff(idx)>=30)&(np.diff(idx)<=90)).all()))


def analyze(folder,seed,window):
    with np.load(folder/f'seed{seed}.npz') as z:
        events = np.zeros((120000,44),np.uint8)
        for j in range(5):
            events[z[f'spikes_A{j+1}'],39+j]=1
        paths = trains(events)
        lengths = z['lengths_um'][:,4:9][:,::-1].astype(float)
        p = z['nodes_um'].astype(float)
    front = angle(p[:,0]-arc_point(p,.25))
    rear = angle(arc_point(p,.5)-p[:,-1])
    panel = [dict(seed=seed,**match(lengths,path,window)) for path in paths]
    valid = [r for r in panel if r['status']=='ok']
    table = {((r['path'][-1]+9)//10)*10:r for r in panel}
    assert len(table)==len(panel)
    original = trace(front,rear,paths)
    rows = []
    paired = []
    old = []
    for row in original:
        if len(row['samples'])>=3:
            subset=[table[q['ms']] for q in row['samples'][:3]]
            if all(s['status']=='ok' for s in subset):
                subset_times = [s['trough'] for s in subset]
                matched = next(v for v in trace(front,rear,subset_times) if v['start']==row['start'])
                if len(matched['samples'])==3:
                    paired.append(dict(seed=seed,**matched))
                    old.append(dict(seed=seed,**row))
            rows.append(dict(seed=seed,start=row['start'],three=[s['status'] for s in subset],
                             band=[s.get('within_band') for s in subset]))
    physical = [dict(seed=seed,**r) for r in trace(front,rear,[r['trough'] for r in valid])]
    return panel, rows, physical, [dict(seed=seed,**r) for r in original],paired,old


def main(window):
    saved = json.loads((DEST/'wave_follow.json').read_text())
    output={}
    for label,folder in [('base',d.STEP.with_suffix('')),('candidate',DEST)]:
        data = [analyze(folder,s,window) for s in range(6)]
        panel,rows,physical,orig,paired,old = [[r for group in groups for r in group] for groups in zip(*data)]
        assert orig == saved[label]['rows']
        valid=[r for r in panel if r['status']=='ok']
        counts={k:sum(r['status']==k for r in panel) for k in ('ok','unconfirmed','censored')}
        summary=summarize(physical)
        print(label,len(panel),counts,'ordered',sum(r.get('ordered',False) for r in panel),
              'band valid',sum(r['within_band'] for r in valid))
        if valid:
            print('lags, drops, spacing',*[np.median(a,axis=0) for a in
              ([r['lag'] for r in valid],[r['drop_um'] for r in valid],[np.diff(r['trough']) for r in valid])])
        print('three',len(rows),sum(r['three']==['ok']*3 for r in rows),sum(all(r['band']) for r in rows))
        print('phys',summary[2])
        print('paired',summarize(old)[2],summarize(paired)[2])
        print('unconfirmed',[(r['seed'],r['start'],r['three']) for r in rows if r['three']!=['ok']*3])
        output[label]=dict(panel=panel,three=rows,physical=physical,summary=summary,paired=paired,old=old)
    (DEST/f'wave_contraction_follow_{window}.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    for window in (1500,2000,2500):
        print(window)
        main(window)
