"""Paired behavior and sweep changes for a delayed copy ablation."""
from matched_hold_cut import DEST,SOURCE,ORDERS,ARMS,graph_for,ix,json,np,cut
from score_matched_field import classify,arc_point,angle,wrap,components
from verify_matched_movement import paired,trains
from hashlib import sha256


def contrast(y):
    a,b=[paired(v) for v in y]
    x=np.stack([d[k].mean(1) for d in (a,b) for k in ('reciprocal_B','reward_vs_blank')])
    test=np.vstack((x[2:],x[2:]-x[:2]))
    joint=int((test>0).all(0).sum())
    return dict(values=x.tolist(),means=x.mean(1).tolist(),joint=joint,
                supported=bool(joint>=5 and (test.mean(1)>0).all()))


def measure(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(xy,.5)
    bend=wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1]))
    r=classify(bend,x[:,45],x[:,39])
    return dict(status=r['status'],waves=len(trains(x)),y=components(x)['center'])


def main():
    panel=[]
    y=[{},{}]
    repeat=np.zeros((2,6),int)
    waves=np.zeros_like(repeat)
    for s in range(6):
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        src=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(src)['seed']==s
        digest=sha256(cut((src/'cast.hold').read_text()).encode()).hexdigest()
        for o in ORDERS:
            for arm in ARMS:
                for k in (-1,1):
                    key=(s,o,arm,k)
                    r,=[v for v in refs if (v['order'],v['arm'],v['sign'])==(o,arm,k)]
                    name=f'{s}-{o}-{arm}-{k}.npz'
                    with np.load(SOURCE/name) as z,np.load(DEST/name) as w:
                        assert w['hold'].item()==digest and w['gy'].item()==5000*k
                        assert w['graph'].item()==r['graph']==ix.base.digest(graph_for(s,o,arm))
                        assert w['channels'].item()==r['channels']
                        a,b=z['trace'],w['trace']
                    assert components(a)==r['metrics']
                    t=np.flatnonzero(a[:,45])
                    n=int(t[0])+1 if len(t) else len(a)
                    np.testing.assert_array_equal(a[:n],b[:n])
                    ms=[measure(a),measure(b)]
                    for i,m in enumerate(ms):
                        y[i][key]=m['y']
                        waves[i,s]+=m['waves']
                        repeat[i,s]+=m['status'] in ('eligible','unbracketed')
                    panel.append(dict(key=key,metrics=ms))
    report=contrast(y)
    report.update(waves=waves.tolist(),repeat=repeat.tolist(),
                  reduced=int((repeat[1]<repeat[0]).sum()),
                  reduction_supported=bool((repeat[1]<repeat[0]).sum()>=5 and repeat[1].sum()<repeat[0].sum()))
    print(report)
    (DEST/'report.json').write_text(json.dumps(dict(summary=report,panel=panel),indent=2))


if __name__=='__main__':
    main()
