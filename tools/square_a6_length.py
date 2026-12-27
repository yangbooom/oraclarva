"""Stored A6 centerline shortening. Count overlapping bursts separately."""
from square_body import OUT,np
from score_square_body import contrast

def main():
    rows=[]
    extended=[]
    data=np.zeros((2,6,2,2,2,3,4))
    for key in np.ndindex(data.shape[:-1]):
        g,s,i,m,b,h=key
        name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
        with np.load(OUT/name) as z:
            x=z['trace']
        with np.load(OUT/'axial'/name) as z:
            np.testing.assert_array_equal(x[:,44],z['events'][:,18])
        p=x[:,:39].reshape(-1,13,3)
        length=np.linalg.norm(p[:,9]-p[:,10],axis=1)*1e6
        assert np.all(length>0)
        spikes=np.flatnonzero(x[:,44])
        n=0
        for j,t in enumerate(spikes):
            if not 1000<=t<10428:continue
            prev=t-spikes[j-1] if j else 99999
            nxt=spikes[j+1]-t if j+1<len(spikes) else 99999
            if prev>=2000 and nxt>=3000 and t+3000<=len(x):
                w=length[t-1]-length[t-1:t+3000]
                extended.append([w.argmax(),w.max(),np.argmax(w>=w.max()/2),np.argmax(w>=1),s])
            if t+2000>len(x):
                rows.append([h,s,t,prev,nxt,*[np.nan]*8])
                continue
            y=length[t-1:t+2000]
            drop=y[0]-y
            lag=drop.argmax()
            rows.append([h,s,t,prev,nxt,lag,drop[lag],drop[368],drop[500],drop[1000],
                         drop[1500],drop[2000],y[0]])
            n+=1
        z=length[999:10428]
        data[key]=((spikes>=1000)&(spikes<10428)).sum(),np.maximum(-np.diff(z),0).sum(),np.ptp(z),n
    x=np.array(rows)
    good=np.isfinite(x[:,5])
    fresh=good&(x[:,3]>=2000)
    print('trials without spikes',sum(data[...,0].ravel()==0),'n',len(x),sum(good))
    for name,mask in [('all',good),('repeat',good&~fresh),('first',fresh),('isolated',fresh&(x[:,4]>=2000)),('burst',fresh&(x[:,4]<2000)),*[(s,fresh&(x[:,1]==s)) for s in range(6)]]:
        a=x[mask]
        ok=(a[:,5]>0)&(a[:,5]<2000)
        if len(a):print(name,len(a),sum(ok),'lag/drop/368/500/1000/1500/2000/base',np.median(a[:,5:],0).round(3),'internal lag',np.median(a[ok,5]) if any(ok) else None)
    z=np.array(extended)
    print('extended',len(z),sum(z[:,0]==3000),np.percentile(z[:,:4],[0,25,50,75,100],0),np.unique(z[:,4],return_counts=True))
    c=contrast(data)
    d=contrast(np.load(OUT/'metrics.npy'))[...,0]
    for u,v in [(c[0],d[0]),(c[0]-c[1],d[0]-d[1])]:
        print('means',u.mean(0).round(3),'agreement with progression',np.sum(u*v[...,None]>0,axis=(0,1,2)),np.sum(u!=0,axis=(0,1,2)))
        print('spike vs shortening',sum((u[...,0]*u[...,1]>0).flat),np.count_nonzero(u[...,0]*u[...,1]))
if __name__=='__main__':
    main()
