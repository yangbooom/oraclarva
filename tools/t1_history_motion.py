"""Separate A27h timing, signed trunk progress and steering in stored T1 histories."""
from audit_turn_transfer import arc_point, angle, wrap
from t1_single import OUT, np, json
from score_pregoro import trains

EDGES = [12395,14305,17005,19444,19999]


def measure(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    trunk=p[:,4:11].mean(1)
    center=p.mean(1)
    axis=p[:,6]-p[:,12]
    head=p[:,0]-arc_point(p,.25)
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    head/=np.linalg.norm(head,axis=1)[:,None]
    ds=np.diff(trunk,axis=0)
    f=(ds*axis[:-1]).sum(1)
    axial_y=f*axis[:-1,1]
    lateral_y=ds[:,1]-axial_y
    shape_y=np.diff(center[:,1]-trunk[:,1])
    stats=np.stack([np.diff(center[:,1]),f,axial_y,lateral_y,shape_y,
                    np.maximum(f,0),np.maximum(-f,0)],axis=1)
    np.testing.assert_allclose(stats[:,0],stats[:,2:5].sum(1),atol=1e-10)
    paths=trains(x)
    assert len(paths)==3 and [v[0] for v in paths]==[6989,11997,17005]
    stages=[stats[l:r].sum(0).tolist() for l,r in zip(EDGES,EDGES[1:])]
    np.testing.assert_allclose(np.sum(stages,axis=0),stats[EDGES[0]:].sum(0),atol=1e-9)
    target=head[14305]
    assert (head[14305:,1]*target[1]>0).all()
    return dict(paths=paths,phases=stages,totals=stats[EDGES[0]:].sum(0).tolist(),
                head_y=head[EDGES,1].tolist(),axis_y=axis[EDGES,1].tolist(),
                dn_forward=int(x[12396:,49].sum()),
                head_positive=[float((head[l:r,1]>0).mean()) for l,r in zip(EDGES,EDGES[1:])],
                loss=abs(wrap(angle(head[EDGES])-angle(head[[14305]])[0])).tolist(),
                projection=float((trunk[-1]-trunk[14305])@target))


def main():
    x=np.load(OUT/'history.npy')
    assert x.shape==(2,2,20000,55)
    np.testing.assert_array_equal(x[0,:,:,46:],x[1,:,:,46:])
    data=[[measure(a) for a in body] for body in x]
    for row in data:
        for c in row:
            print('forward',c['dn_forward'],'totals',np.round(c['totals'],2),'head',np.round(c['head_y'],3),
                  'axis',np.round(c['axis_y'],3),'positive',np.round(c['head_positive'],3),
                  'loss',np.round(c['loss'],1),'projection',round(c['projection'],2))
        print('contrast',np.round(np.subtract(row[1]['phases'],row[0]['phases']),2))
    (OUT/'history_motion.json').write_text(json.dumps(dict(edges=EDGES,columns=['center_y','forward','axial_y','lateral_y','shape_y','positive','negative_magnitude'],rows=data),indent=2))


if __name__=='__main__':
    main()
