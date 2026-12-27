"""First head choice versus rear direction on archived balanced gradients."""
from balanced_motion import OUT,np,ORDERS
from choice_transfer import first

def hit(mask):
    z=np.flatnonzero(mask)
    return int(z[0]) if len(z) else np.nan

def measure(x):
    p=x[:,:39].reshape(-1,13,3)
    def angle(i,j):
        d=p[:,i]-p[:,j]
        return np.degrees(np.arctan2(d[:,1],-d[:,0]))
    head=angle(0,3)
    t,side=first(head)
    if t<0:return None
    h=head[t:]*side
    r=angle(6,12)[t:]*side
    opposite=hit(r<=-5)
    same=hit(r>=5)
    return [t,side,opposite,same,hit(h<=-30),hit(r>=30),r[-1],
            len(r)>=1000 and min(r[-1000:])>=5, len(r)>=1000 and max(r[-1000:])<=-5,
            float(np.min(r[same:])>=5) if np.isfinite(same) else 0,
            len(r),r[1000] if len(r)>1000 else np.nan,r[5000] if len(r)>5000 else np.nan,
            r[10000] if len(r)>10000 else np.nan, np.sign(p[-1,:,1].mean())*side,
            np.sign(head[t]-angle(6,12)[t])*side]

def main():
    values=np.full((2,6,2,2,2,2,16),np.nan)
    for key in np.ndindex(values.shape[:-1]):
        with np.load(OUT/('-'.join(map(str,key))+'.npz')) as z:
            assert z['gy']==5000*(2*key[-1]-1)
            row=measure(z['trace'])
            if row is not None:values[key]=row
    for m in range(2):
        for i in range(2):
            y=values[m,:,i].reshape(-1,16)
            w=y[np.isfinite(y[:,0])]
            print(m,ORDERS[i],len(w),'missing 1s',sum(w[:,10]<1000),'inconsistent bend',sum(w[:,15]!=1))
            print('opp5, same5, headflip, same30, n/median ms',np.isfinite(w[:,2:6]).sum(0),np.nanmedian(w[:,2:6],0))
            print('opp before same',sum(np.nan_to_num(w[:,2],nan=20000)<np.nan_to_num(w[:,3],nan=20000)),
                  'already opp',sum(w[:,2]==0),'same then held',sum(w[:,9]),'terminal plus/minus',w[:,7:9].sum(0),
                  'end Y same',sum(w[:,14]>0))
            print('1,5,10,end [same,opp,n]',[[sum(v>=5),sum(v<=-5),sum(np.isfinite(v))] for v in w[:,[11,12,13,6]].T])
            print('opposite then same',sum(w[:,2]<w[:,3]),'opp then 30',sum(w[:,2]<w[:,5]),'30 held',sum((w[:,7]>0)&np.isfinite(w[:,5])))
    z=values.reshape(-1,16)
    z=z[np.isfinite(z[:,0])]
    print("all",len(z),"first opposite quantiles",np.nanpercentile(z[:,2],[0,25,50,75,100]),"same",np.nanmedian(z[:,3]),"30 end",sum(z[:,6]>=30),"30 lag",np.nanmedian(z[:,5]),"terminal opp but same Y",sum((z[:,8]>0)&(z[:,14]>0)))
    print('across orders')
    for m in range(2):
        a,b=[values[m,:,i].reshape(-1,16) for i in range(2)]
        z=np.isfinite(a[:,0]+b[:,0])
        print(m,sum(z),sum(a[z,1]==b[z,1]),sum((a[z,1]*a[z,6]>=5)&(b[z,1]*b[z,6]<=-5))+sum((b[z,1]*b[z,6]>=5)&(a[z,1]*a[z,6]<=-5)))
if __name__=='__main__':
    main()
