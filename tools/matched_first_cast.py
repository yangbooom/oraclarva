"""Separate baseline memory differences from odor-evoked differences before movement."""
from matched_replay import DEST,GROUPS,ORDERS,np,json
from score_matched_replay import read

CHANNELS=dict(mbon=[7,8],pdm=[4],steer=[0,1],cast=[5,6],drive=[3],mdn=[2])


def first(x):
    hit=np.flatnonzero(x.any(1))
    return int(hit[0]) if hit.size else None


def timing(x,blank):
    if x.shape!=blank.shape or x.ndim!=3 or x.shape[1:]!=(2,9):
        raise ValueError('invalid replay pair')
    t=first(x[:,:,5:7].any(2))
    end=len(x) if t is None else t+1
    diff=x[:,0]-x[:,1]
    baseline=blank[:,0]-blank[:,1]
    def times(d):
        return {key:first(d[:,cols]) for key,cols in CHANNELS.items()}
    return dict(first=t,raw=times(diff),net=times(diff-baseline),
                blank_equal=bool(np.array_equal(x[:end],blank[:end])),
                first_diff=bool(t is not None and diff[t,5:7].any()))


def main():
    rows=[]
    for s in range(6):
        for o in ORDERS:
            blank=read(s,o,'blank',0)
            for a in GROUPS:
                for k in (-1,1):
                    r=timing(read(s,o,a,k),blank)
                    rows.append(dict(seed=s,order=o,source=a,sign=k,**r))
    for mode in ('raw','net'):
        for key in CHANNELS:
            hits=[r for r in rows if r[mode][key] is not None]
            print(mode,key,len(hits),sum(r['first'] is None or r[mode][key]<=r['first'] for r in hits))
    print('equal through first',sum(r['blank_equal'] for r in rows),'different first',sum(r['first_diff'] for r in rows))
    (DEST/'first.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
