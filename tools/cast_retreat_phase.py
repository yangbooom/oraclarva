"""Separate anterior shortening from projected shape loss in saved trajectories."""
from run_brain_crawl import ROOT, SEGS, interval_audit, np

BASE = ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1'


def split(p, length):
    axis = p[:-1, 6] - p[:-1, 12]
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    d = (np.diff(p, axis=0)*axis[:, None]).sum(2)
    front = d[:, :4].sum(1)/13
    anchor = 4*d[:, 4]/13
    shorten = np.diff(length[:, :4], axis=0)@np.arange(1, 5)/13
    shape = front-anchor-shorten
    return axis, d.mean(1), np.column_stack((anchor, shorten, shape, d[:, 4:].sum(1)/13))


def baseline():
    rows = []
    for seed in range(6):
        with np.load(BASE/'crawl_v98'/f'seed{seed}.npz') as z:
            e = {n:z['spikes_'+n] for n in SEGS}
            p, l, c = z['nodes_um'].astype(float), z['lengths_um'].astype(float), z['casts']
        for a, b in interval_audit(e)[0]:
            times = [a]+[int(v[(a<v)&(v<b)].item()) for v in (e[n] for n in SEGS[2:])]
            if not np.all((300<=np.diff(times)) & (np.diff(times)<=900)):
                continue
            t = np.r_[a, np.arange((a//10+1)*10,b,10), b]
            def interp(x):
                f = (t%10/10).reshape((-1,)+(1,)*(x.ndim-1))
                return x[t//10]*(1-f)+x[t//10+1]*f
            _, q, parts = split(interp(p), interp(l))
            np.testing.assert_allclose(parts.sum(1),q,atol=1e-9)
            late = np.clip((t[1:]-times[-1])/np.diff(t),0,1)
            post = ((t[:-1,None]>=c)&(t[:-1,None]<c+2000)).any(1)
            flags = np.stack([np.ones_like(late), late, post, parts[:,1]<0])
            rows.append((seed,int(any((c>=a)&(c<b))),flags@(parts*(q<0)[:,None])))
    assert len(rows)==97
    dx = np.stack([np.mean([x for s,k,x in rows if s==i and k],0)-
                   np.mean([x for s,k,x in rows if s==i and not k],0) for i in range(6)])
    print('all, late, post2s, shortening / anchor length shape remainder, total')
    print(dx.mean(0).round(2), dx.mean(0).sum(1).round(2), (dx<0).sum(0))


def contact():
    from contact_slip import SOURCE, DEST, OUT, NAME
    for label, source in [('step',SOURCE),('boundary',DEST)]:
        with np.load(source/NAME) as z, np.load(OUT/(label+'.npz')) as u:
            trace = z['trace']
            slip = u['slip'][1:,:,:4].astype(float)
        xyz = trace[:,:39].reshape(-1,13,3)*1e6
        axis, q, parts = split(xyz[:,:,:2], np.linalg.norm(np.diff(xyz,axis=1),axis=2))
        casts = np.flatnonzero(trace[:,45])
        t = np.arange(1,len(trace))
        post = ((t[:,None]>=casts)&(t[:,None]<casts+2000)).any(1)
        w = slip[...,0]
        v = (slip[...,1:3]*axis[:,None,None]).sum(3)*1000
        print(label,casts,'post, shortening, retreat ms, retreat um, parts, loaded axial um/s, negative impulse fraction')
        for window in (post,~post):
            for narrow in (parts[:,1]<0,parts[:,1]>=0):
                m = window & narrow & (q<0)
                print(window is post,(parts[m,1]<0).all(),m.sum(),q[m].sum().round(2),
                      parts[m].sum(0).round(2),np.average(v[m],weights=w[m]).round(2),
                      np.average(v[m]<0,weights=w[m]).round(3))


if __name__=='__main__':
    baseline()
    contact()
