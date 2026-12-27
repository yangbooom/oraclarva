"""Offline aligned-run detection in Step 98, at the archived 10 ms sampling."""
from audit_turn_transfer import arc_point, angle, wrap, head_sweeps
from wave_follow import d, np, json, DEST


def check(seed,row):
    with np.load(d.STEP.with_suffix('')/f'seed{seed}.npz') as z:
        p=z['nodes_um'].astype(float)
        spikes={s:z['spikes_'+s].tolist() for s in d.crawl.SEGS}
    assert p.shape==(12000,13,2) and np.isfinite(p).all()
    cycles,reasons=d.crawl.interval_audit(spikes)
    assert len(cycles)==row['all_cycles']['cycles']
    mid=arc_point(p,.5)
    tail=p[:,-1]
    axis=mid-tail
    bend=wrap(angle(p[:,0]-mid)-angle(axis))
    straight=(np.lib.stride_tricks.sliding_window_view(abs(bend),101).max(axis=1)<10)
    def advances(q):
        half=((q[50:]-q[:-50])*axis[:-50]).sum(1)>0
        return half[:-50]&half[50:]
    a,b=advances(tail),advances(p.mean(1))
    valid=straight&a&b
    times=np.arange(len(valid))*10
    windows=times[valid]
    def score(intervals):
        return [int(sum(mask[(times>=lo)&(times+1000<=hi)].any() for lo,hi in intervals))
                for mask in (straight,a,b,a&b,straight&a,straight&b,valid)]
    ons=[int(z[0]) for z in head_sweeps(bend)]
    statuses=[]
    for i,(on,off,_) in enumerate(head_sweeps(bend)):
        end=ons[i+1] if i+1<len(ons) else len(p)
        possible=windows[windows>=off*10]
        finish=possible[0]+1000 if possible.size else None
        statuses.append('run' if finish is not None and finish<end*10 else
                        'resweep' if end<len(p) else 'unresolved')
    all_intervals=list(zip(spikes['A5'][:-1],spikes['A5'][1:]))
    rejected=[r for r in all_intervals if r not in cycles]
    hit_end=sum(bool(((windows+1000>=lo)&(windows+1000<hi)).any()) for lo,hi in cycles)
    panel=json.loads((DEST/'wave_contraction_follow_2000.json').read_text())['base']['panel']
    paired={r['path'][0] for r in panel if r['seed']==seed and r['status']=='ok'}
    confirmed=[c for c in cycles if c[0] in paired]
    result=dict(seed=seed,cycles=len(cycles),hit=score(cycles),end_only=hit_end,
                confirmed=len(confirmed),confirmed_hit=score(confirmed)[-1],
                rejected=len(rejected),reject_hit=score(rejected)[-1],windows=len(windows),
                bouts=int(np.sum(np.diff(np.r_[False,valid].astype(int))==1)),
                first=statuses[0] if statuses else 'absent',sweeps=len(statuses),runs=statuses.count('run'),
                resweep=statuses.count('resweep'))
    print(result)
    return result


if __name__=='__main__':
    rows=[check(row['seed'],row) for row in sorted(json.loads(d.STEP.read_text())['runs'],key=lambda r:r['seed'])]
    print(np.sum([r['hit'] for r in rows],axis=0))
    print({k:sum(r[k] for r in rows) for k in rows[0] if k not in ('hit','first','seed')})
    (d.STEP.parent/'crawl_alignment_check.json').write_text(json.dumps(rows,indent=2))
