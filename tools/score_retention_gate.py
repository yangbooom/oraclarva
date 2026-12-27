"""Test separation on observed spike histories only, without retuning the model."""
from retention_gate import OUT,ORDERS,np,json,aggregate


def separation(x):
    if x.shape!=(6,2,2,3) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError('invalid gate panel')
    floor=float(x[...,2].max())
    peaks=x[...,:2].max((1,2))
    same_graph=(x[...,:2]>floor).all(-1).any((1,2))
    return dict(same_graph=int(same_graph.sum()),floor=floor,peaks=peaks.tolist(),both=int((peaks>floor).all(1).sum()),
                at_eight=int((peaks>8).all(1).sum()))


def paired(peaks):
    if peaks.shape!=(6,2,2,3,3,14) or not np.isfinite(peaks).all() or (peaks<0).any():
        raise ValueError('incomplete paired peaks')
    lhs,rhs=peaks[:,:,0],peaks[:,:,1]
    flips=(lhs>8)!=(rhs>8)
    return dict(flips=flips.sum((0,1,3,4)).tolist(),
                distinct_seeds=flips.any((1,3,4)).sum(0).tolist(),
                max_gap=np.abs(lhs-rhs).max((0,1,3,4)).tolist())


def score(rows):
    maxima=np.full((6,2,2,3),np.nan)
    coincident=np.full_like(maxima,np.nan)
    by_cell=np.full((*maxima.shape,3,14),np.nan)
    loss=np.zeros((3,4))
    changed=np.zeros((3,6),int)
    for r in rows:
        s=r['seed']
        a=(*ORDERS,'rest').index(r['arm'])
        key=(s,ORDERS.index(r['order']),('A+','B+').index(r['group']),a)
        data=np.asarray(r['data'])
        target=np.asarray(r['target'],bool)
        if not 0<=s<6 or np.isfinite(maxima[key]) or data.shape!=(3,3,14):
            raise ValueError('invalid or duplicate gate measurement')
        if aggregate(data[:,0],data[:,1],target)!=r['stats'] or (data[:,2]>data[:,0]).any():
            raise ValueError('inconsistent peak')
        by_cell[key]=data[:,2]
        maxima[key]=r['stats'][0]
        coincident[key]=data[:,2].max()
        if r['changed'] and coincident[key]<=8:
            raise ValueError('depression without an eligible gate')
        changed[a,s]+=r['changed']
        loss[a]+=np.sum(r['overlap'],0)
    return dict(paired=paired(by_cell),raw=separation(maxima),eligible=separation(coincident),
                changes=changed.tolist(),loss=loss.tolist(),
                inactive_seed_gate=bool((maxima[[2,4,5],:,:,:2]>8).any()))


if __name__=='__main__':
    result=score(json.loads((OUT/'gate.json').read_text()))
    (OUT/'gate_summary.json').write_text(json.dumps(result,indent=2))
    print(result)
