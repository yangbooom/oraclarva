"""Additive phase attribution of stored world-Y contact motion and node displacement."""
import numpy as np
from contact_slip import SOURCE, DEST, OUT, NAME


def waves(trace):
    seq = []
    for start in np.flatnonzero(trace[:,43]):
        path = [int(start)]
        for index in (42,41,40,39):
            times = np.flatnonzero(trace[:, index])
            later = times[times > path[-1]]
            if not later.size or not 300 <= later[0]-path[-1] <= 900:
                break
            path.append(int(later[0]))
        if len(path) == 5:
            seq.append(path)
    return seq


def analyze(name, trace, edges):
    with np.load(OUT/(name+'.npz')) as data:
        assert data['fields'][2]=='vy_mm_s'
        slip = data['slip']
    weights = slip[...,0]
    vy = slip[...,2]*1000
    y = trace[:,1:39:3]*1e6
    # Initial Y = 0 for the straight body. Use the archived first sample for parity.
    pos = np.vstack((y[0],y))
    pieces = np.stack([weights*np.maximum(sign*vy,0) for sign in (1,-1)],axis=-1)
    by_tick = pieces.sum(axis=(1,2))/weights.sum()
    head_net = ((pieces[:,:,:4,0]-pieces[:,:,:4,1]).sum(axis=(1,2)) / weights.sum())
    stats = []
    for left,right in zip(edges,edges[1:]):
        change = pos[right]-pos[left]
        plus,minus = by_tick[left:right].sum(axis=0)
        h = head_net[left:right].sum()
        stats.append([change.mean(),change[0],change[:4].mean(),change[4:].mean(),plus,minus,plus-minus,h,plus-minus-h])
    result = np.array(stats)
    np.testing.assert_allclose(result[:,0].sum(),(y[-1]-y[0]).mean(),atol=1e-10)
    np.testing.assert_allclose(result[:,6].sum(),np.sum(weights*vy)/weights.sum(),atol=1e-10)
    print(name, 'center, tip, head0-3, rear4-12 um, positive, negative, net, head net, rear net um/s')
    for l,r,values in zip(edges,edges[1:],result):
        print(l,r,values.round(3))
    return result


def main():
    with np.load(SOURCE/NAME) as s,np.load(DEST/NAME) as b:
        step,boundary = s['trace'],b['trace']
    casts = [np.flatnonzero(t[:,45]).tolist() for t in (step,boundary)]
    assert casts[0]==casts[1][:2] and len(casts[1])==3
    paths = [waves(t) for t in (step,boundary)]
    print('casts',casts,'waves',paths)
    edges = sorted({0,len(step),*casts[1],*(t for p in paths for w in p for t in (w[0],w[-1]+1))})
    x = analyze('step',step,edges)
    y = analyze('boundary',boundary,edges)
    print('step minus boundary', (x[:,0]-y[:,0]).round(3))
    for a,b in zip(casts[1],casts[1][1:]+[len(step)]):
        print(a,b, [row[edges.index(a):edges.index(b)].sum(axis=0).round(3) for row in (x,y)])
    for series,seq in zip((x,y),paths):
        for w in seq:
            print(w, series[edges.index(w[0]):edges.index(w[-1]+1)].sum(axis=0).round(3))


if __name__ == '__main__':
    main()
