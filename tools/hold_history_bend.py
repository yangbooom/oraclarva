"""Evaluate the crossed bends exactly at the original second onset."""
from score_hold_history import OUT,arc_point,angle,wrap,head_sweeps,np,json,cases


def sample(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(xy,.5)
    return wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1]))


def check(key):
    tag='-'.join(map(str,key))
    bend=np.empty((2,2,20000))
    for i,j in np.ndindex(2,2):
        with np.load(OUT/f'{tag}_{i}{j}.npz') as z:
            bend[i,j]=sample(z['trace'])
    t=int(head_sweeps(bend[0,0])[1][0])
    values=bend[:,:,t]
    count=[[len(head_sweeps(b[:t+1])) for b in row] for row in bend]
    ongoing=[head_sweeps(b)[0][1]>t for b in bend[1]]
    ok=bool((abs(values[0])>20).all() and (abs(values[1])<20).all()
            and count==[[2,2],[1,1]] and not any(ongoing))
    return dict(key=key,t=t,angles=values.tolist(),counts=count,ongoing=ongoing,ok=ok)


if __name__=='__main__':
    rows=[check(k) for k in cases()]
    for r in rows:
        print(r['key'],r['ok'],np.round(r['angles'],3).tolist(),r['ongoing'])
    (OUT/'bend.json').write_text(json.dumps(rows,indent=2))
