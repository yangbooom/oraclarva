"""Direction-specific A27h events during the recorded A18b waves."""
from pair_touch_factorial import np,json,FULL,DEST


def intervals(events):
    peaks=[np.flatnonzero(events[12000:22000,j])+12000 for j in range(25,31)]
    if any(len(x)!=2 for x in peaks):
        raise ValueError('not a pair of complete backward waves')
    series=np.stack(peaks,axis=1)
    if not np.all(np.diff(series,axis=1)==592):
        raise ValueError('unexpected reverse propagation')
    mask=np.zeros(len(events),bool)
    for row in series:
        mask[row[0]:row[-1]+1]=True
    return series,mask


def main():
    rows=[]
    for s in range(6):
        ref=None
        for m in ('11','10','01','00'):
            p=FULL/f'{s}-shared.npz' if m=='11' else DEST/f'{s}-{m}.npz'
            with np.load(p) as z:
                x,y=z['trace'],z['events']
            peaks,mask=intervals(y)
            if ref is None:
                ref=peaks
            i,j=peaks[0,0],peaks[-1,-1]
            rows.append(dict(seed=s,mode=m,starts=peaks[:,0].tolist(),
                             change=(peaks[:,0]-ref[:,0]).tolist(),
                             forward=y[mask,13:19].sum(0).tolist(),
                             tail_shift=float(1e6*(x[j,36]-x[i-1,36]))))
    for m in ('11','10','01','00'):
        rs=[r for r in rows if r['mode']==m]
        print(m,'A27h',np.sum([r['forward'] for r in rs],0),'tail X',
              np.round([r['tail_shift'] for r in rs],1),'start shifts',[r['change'] for r in rs])
    (DEST/'overlap.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
