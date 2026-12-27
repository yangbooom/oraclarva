"""Stored donor movement and bilateral exposure in balanced_onset windows."""
from balanced_dynamic import DEST,A,SOURCE,ORDERS,ix,np,concentrations
from audit_movement_exposure import adaptation_drive
with np.load(DEST/'onset.npz') as z:
    times=z['onset']
rows=[]
for s,i,h in np.ndindex(6,2,4):
    j,d=divmod(h,2)
    k=2*j-1
    width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
    with np.load((A,SOURCE)[d]/f'{s}-{ORDERS[i]}-omit-{k}.npz') as z:
        x=z['trace']
    c=concentrations(x,k,width)
    drive=adaptation_drive(c)
    on=np.flatnonzero((abs(drive)>1e-12).any(1))
    t=int(on[0]) if len(on) else 20000
    assert times[s,i,h]==t
    if t==20000:
        assert s==5
        continue
    assert 0<t<=18000
    p=x[t-1:t+2000,:39].reshape(-1,13,3)[:,:,:2]*1e6
    def turn(a,b):
        v=p[:,a]-p[:,b]
        angle=np.degrees(np.unwrap(np.arctan2(v[:,1],-v[:,0])))
        return angle[-1]-angle[0]
    dy=p[-1,:,1]-p[0,:,1]
    r=c[t:t+2000]
    u=drive[t:t+2000]
    both=((r==1).all(1)|(r==0).all(1))
    rows.append([s,k,t,turn(0,3),turn(6,12),dy[0],dy.mean(),dy[12],*r.mean(0),abs(r[:,1]-r[:,0]).mean(),
                 (r==0).all(1).sum(),(r==1).all(1).sum(),(u[:,0]*u[:,1]<0).sum(),abs(u[:,0]-u[:,1]).mean(),
                 np.sum(x[:t,45]),np.sum(x[t:t+2000,45]),k*dy[0],k*dy.mean(),np.linalg.norm(p[-1].mean(0)-p[0].mean(0))])
v=np.array(rows)
for s in range(5):
    y=v[v[:,0]==s]
    print(s,'t,head/rear turn,head/center/tail, exposure',np.round(y[:,2:15].mean(0),3))
for k in (-1,1,0):
    y=v[v[:,1]==k] if k else v
    print(k,len(y),'mean',np.round(y.mean(0),3),'median abs',np.round(np.median(abs(y),0),3))
    print('counts',np.sum(y[:,[11,12,15,16,17,18]]>0,0),'same',sum(y[:,3]*y[:,4]>0))
print('time range',v[:,2].min(),v[:,2].max())
print('opposite',sum(v[:,3]*v[:,4]<0),'equal',sum(v[:,3]*v[:,4]==0),'prior casts',np.unique(v[:,15]),'clipped',sum(v[:,11]+v[:,12]>0))
print('paired onsets',np.array_equal(times[:,:,:2],times[:,:,2:]))
