"""Compare reciprocal effects and paired seeds without pooling repeated histories."""
from retention_transfer import OUT,np,json,score,donors


def load(name):
    with np.load(OUT/f'{name}.npz') as z:
        panel=z['panel']
    recorded=json.loads((OUT/f'{name}.json').read_text())
    if any(recorded[k]!=v for k,v in score(panel).items()):
        raise ValueError(f'inconsistent {name} panel')
    return panel


def agreement(x,y):
    left=np.array(score(x)['seed'])
    right=np.array(score(y)['seed'])
    pass_left=(left[:,:,0]>0)&(left[:,:,1]<0)
    pass_right=(right[:,:,0]>0)&(right[:,:,1]<0)
    return dict(both=(pass_left&pass_right).sum(0).tolist(),
                lost=(pass_left&~pass_right).sum(0).tolist(),
                gained=(~pass_left&pass_right).sum(0).tolist(),
                neither=(~pass_left&~pass_right).sum(0).tolist(),
                same_seed_both_odors=int((pass_left&pass_right).all(1).sum()))


def main():
    natural,uniform,pre,post,cross=map(load,('transfer','uniform','bilateral_mean','post_mean','cross'))
    a,b=donors(natural,cross)
    np.testing.assert_array_equal(a+b,natural+cross)
    np.testing.assert_array_equal(uniform[...,0,:],uniform[...,1,:])
    results={}
    for name,l,r in [('donors',a,b),('pre_post',pre,post),
                     ('natural_pre',natural,pre),('natural_post',natural,post)]:
        results[name]=dict(raw=agreement(l,r),net=agreement(l-uniform,r-uniform))
        print(name,results[name])
    (OUT/'control_overlap.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
