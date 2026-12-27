"""Matched post-sweep activation and tail progress. No threshold fitting."""
from collections import Counter
import json
from statistics import median
import numpy as np
from count_post_sweep import angle,arc_point,wrap,head_sweeps,cycles
from observe_bilateral import DEST


def asymmetry(activation):
    if activation.ndim!=3 or activation.shape[1:]!=(3,2) or len(activation)<2:
        raise ValueError('expected A4-A6 bilateral history')
    amp=np.ptp(activation,axis=0)
    total=amp.sum(axis=1)
    if np.any(total==0):
        return None
    return float(np.median(np.abs(amp[:,0]-amp[:,1])/total))


def wave_info(x,lo,hi):
    xy=x[:, :39].reshape(-1,13,3)[:,:,:2]
    # Step rows contain the post-step position. Use the last pose before onset.
    if lo<=0 or hi>len(x) or hi<=lo:
        raise ValueError('incomplete wave')
    start=xy[lo-1]
    end=xy[hi-1]
    axis=start[6]-start[12]
    norm=np.linalg.norm(axis)
    if norm==0:
        raise ValueError('degenerate axis')
    tail=float((end[12]-start[12])@(axis/norm)*1e6)
    a,b=angle(np.array([start[6]-start[9],start[9]-start[12]]))
    return dict(lo=lo,hi=hi,period=hi-lo,bend=float(abs(wrap(a-b))),tail=tail,
                asym=asymmetry(x[lo:hi,52:58].reshape(-1,3,2)))


def classify(trace):
    xy=trace[::10,:39].reshape(-1,13,3)[:,:,:2]
    bend=wrap(angle(xy[:,0]-arc_point(xy,.25))-angle(arc_point(xy,.5)-xy[:,-1]))
    windows=[(10*a,10*b) for a,b,_ in head_sweeps(bend,start_deg=40)]
    spikes=[np.flatnonzero(trace[:,38+i]) for i in range(6,0,-1)]
    ranks=Counter()
    rows=[]
    for a,b in cycles(spikes):
        if not a:
            continue
        lo,hi=int(a),int(b)
        row=wave_info(trace,lo,hi)
        before=[end for start,end in windows if end<=lo]
        if any(start<hi and end>lo for start,end in windows):
            kind='overlap'
        elif before:
            end=max(before)
            ranks[end]+=1
            kind={1:'first',2:'second'}.get(ranks[end],'control')
        else:
            kind='control'
        rows.append(dict(kind=kind,**row))
    rejected=Counter()
    for lo,hi in zip(spikes[0],spikes[0][1:]):
        inside=[w[(w>lo)&(w<hi)] for w in spikes[1:]]
        if not lo:
            rejected['no_pre_pose']+=1
        elif any(len(w)==0 for w in inside):
            rejected['missing_short' if hi-lo<1000 else 'missing']+=1
        elif any(len(w)>1 for w in inside):
            rejected['multiple']+=1
        elif any(a[0]>=b[0] for a,b in zip(inside,inside[1:])):
            rejected['order']+=1
    incomplete=max(0,len(spikes[0])-1-len(rows))
    if sum(rejected.values())!=incomplete:
        raise ValueError('wave accounting failed')
    return dict(windows=len(windows),incomplete=incomplete,rejected=dict(rejected),
                spikes_a6_to_a1=[len(w) for w in spikes],rows=rows)


def pair(rows):
    controls=[r for r in rows if r['kind']=='control' and r['asym'] is not None]
    out=[]
    for r in rows:
        if r['kind'] not in ('first','second') or r['asym'] is None or not controls:
            continue
        def distance(c):
            return abs(c['period']-r['period'])/5000+abs(c['bend']-r['bend'])/90
        c=min(controls,key=lambda c:(distance(c),c['lo']))
        out.append(dict(kind=r['kind'],lo=r['lo'],control=c['lo'],distance=distance(c),
                        asym=r['asym']-c['asym'],tail=r['tail']-c['tail']))
    return out


def summarize(records):
    if len(records)!=12 or {(r['seed'],r['sign']) for r in records}!={(s,k) for s in range(6) for k in (-1,1)}:
        raise ValueError('missing trial')
    result={}
    for kind in ('first','second'):
        values={}
        for s in range(6):
            matches=[m for r in records if r['seed']==s for m in r['pairs'] if m['kind']==kind]
            if matches:
                values[s]=dict(n=len(matches),asym=median(m['asym'] for m in matches),
                               tail=median(m['tail'] for m in matches))
        result[kind]=values
    shared=set(result['first'])&set(result['second'])
    supports=[]
    for s in sorted(shared):
        a,b=result['first'][s],result['second'][s]
        if a['asym']>0 and a['tail']<0 and abs(b['asym'])<abs(a['asym']) and abs(b['tail'])<abs(a['tail']):
            supports.append(s)
    result.update(shared=sorted(shared),support=supports,
                  decision='insufficient' if len(shared)<5 else 'supported' if len(supports)>=5 else 'not_supported')
    return result


def main():
    records=[]
    for seed in range(6):
        for sign in (1,-1):
            with np.load(DEST/f'{seed}_{sign}.npz') as z:
                x=z['trace']
            if x.shape!=(120000,58) or not np.isfinite(x).all():
                raise ValueError('invalid trace')
            data=classify(x)
            records.append(dict(seed=seed,sign=sign,pairs=pair(data['rows']),**data))
    result=summarize(records)
    (DEST/'report.json').write_text(json.dumps(dict(summary=result,records=records),indent=2))
    print(result)
    rows=[v for r in records for v in r['rows']]
    print(Counter(v['kind'] for v in rows),'inactive',sum(v['asym'] is None for v in rows),
          'incomplete',sum(r['incomplete'] for r in records),
          'matched',sum(len(r['pairs']) for r in records))


if __name__=='__main__':
    main()
