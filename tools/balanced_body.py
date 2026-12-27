"""Decompose the 192 archived balanced-valence physical recall traces."""
from balanced_motion import OUT,np,json,assess,components
from choice_transfer import first

ref=np.load(OUT/'center.npy')
report=json.loads((OUT/'score.json').read_text())
panel=np.empty((*ref.shape,10))
for key in np.ndindex(ref.shape):
    with np.load(OUT/('-'.join(map(str,key))+'.npz')) as z:
        x=z['trace']
        assert z['gy']==(2*key[-1]-1)*5000
    p=x[:,:39].reshape(-1,13,3)
    def angle(i,j):
        d=p[:,i]-p[:,j]
        return np.degrees(np.arctan2(d[:,1],-d[:,0]))
    h,hs=first(angle(0,3))
    q=angle(6,12)
    t,ts=first(q)
    c=components(x)
    panel[key]=hs,ts,q[-1],c['forward'],c['backward'],c['lateral'],c['center'],c['tail'],h,t
np.testing.assert_allclose(panel[...,6],ref,rtol=0,atol=1e-8)
for m,x in enumerate(panel):
    sign=1-2*m
    v=np.stack([assess(sign*y)['seed'] for y in np.moveaxis(x[...,:8],-1,0)],-1)
    np.testing.assert_allclose(v[...,6],report['arms'][m]['seed'],rtol=0,atol=1e-8)
    print(m,'mean',v.mean(0).round(3),'positive',(v>1e-8).sum(0))
    print('seeds',v[:,:,[2,5,6]].round(2))
    h,r=x[...,0],x[...,1]
    print('head/rear/success',(h!=0).sum(),(r!=0).sum(),((r==h)&(r!=0)&(x[...,9]>x[...,8])).sum())
    for i in (0,1):
        changed=x[:,:,0,:,:,i]!=x[:,:,1,:,:,i]
        for mask in (changed,~changed):
            y=sign*np.where(mask[:,:,None],x[...,6],0)
            print(i,mask.sum((0,1,3)),np.round(assess(y)['mean'],3))
    print('zero seed',np.max(abs(v[5])))
    print('prop',np.round((v[...,3]+v[...,4]).mean(0),3))
    for i in (0,1):
        l,r=x[:,:,0,:,:,i],x[:,:,1,:,:,i]
        print('flips and one missing',i,(l*r<0).sum((0,1,3)),((l==0)!=(r==0)).sum((0,1,3)))
    print('both centers',report['arms'][m]['both'],'joint',report['joint'])
