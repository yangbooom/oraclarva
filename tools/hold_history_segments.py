"""Locate post-A1 body divergence on identical original sensory histories."""
from hold_history_bend import OUT, cases, np, json, wrap, sample, head_sweeps


def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if ids.size else None


def analyze(key):
    tag='-'.join(map(str,key))
    with np.load(OUT/f'{tag}_00.npz') as a,np.load(OUT/f'{tag}_10.npz') as b:
        x,y=a['trace'],b['trace']
    np.testing.assert_array_equal(x[:,45:],y[:,45:])
    t=int(head_sweeps(sample(x))[1][0])
    wave=[int(np.flatnonzero(x[:,j])[0]) for j in range(43,38,-1)]
    assert all(300<=v<=900 for v in np.diff(wave))
    a1=wave[-1]
    t5=[int(np.flatnonzero(z[:,43])[1]) for z in (x,y)]
    p=np.stack([z[:,:39].reshape(-1,13,3)*1e6 for z in (x,y)])
    mid=(p[:,:,1:]+p[:,:,:-1])/2
    vectors=p[:,:,:-1]-p[:,:,1:]
    ang=np.degrees(np.arctan2(vectors[...,1],vectors[...,0]))
    diff=wrap(ang[0]-ang[1])
    dist=np.linalg.norm(mid[0]-mid[1],axis=2)
    xyz=first((x[:,:39]!=y[:,:39]).any(1))
    event=first((x[:,39:44]!=y[:,39:44]).any(1))
    segments=[]
    for j in range(12):
        u=first(dist[:,j]>1)
        segments.append(dict(node=j,um=u,deg=first(abs(diff[:,j])>1),
                             deg_at_um=None if u is None else float(diff[u,j]),
                             deg_resweep=float(diff[t,j]),um_resweep=float(dist[t,j])))
    return dict(key=key,wave=wave,next_A5=t5,xyz=xyz,axial=event,resweep=t,segments=segments)


if __name__=='__main__':
    rows=[analyze(k) for k in cases()]
    for r in rows:
        t=r['wave'][-1]
        print(r['key'],t,[None if v is None else v-t for v in (r['xyz'],r['axial'],r['resweep'],*r['next_A5'])])
    for j in range(12):
        out=[]
        for k in ('um','deg'):
            vals=[r['segments'][j][k]-r['wave'][-1] for r in rows if r['segments'][j][k] is not None]
            before=sum(r['segments'][j][k] is not None and r['segments'][j][k]<=r['resweep'] for r in rows)
            out.append((min(vals),max(vals),before) if vals else None)
        print(j,out, [round(np.median([abs(r['segments'][j][k]) for r in rows]),3)
                        for k in ('deg_resweep','um_resweep')])
    (OUT/'segment_timing.json').write_text(json.dumps(rows,indent=2))
