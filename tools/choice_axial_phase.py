"""Pre-motor wave phase and subsequent lateral displacement from stored traces."""
from choice_neural import read,ARMS,DEST,np
from collections import Counter

def phase(x,t):
    p=np.flatnonzero(x[:t,43])
    if not len(p):return 'none'
    u=p[-1]
    for seg in (4,3,2,1):
        ix=np.flatnonzero(x[u+300:min(u+901,t),38+seg])
        if not len(ix):return f'A{seg+1}' if t-u<=900 else 'expired'
        u+=300+ix[0]
    return 'done'

def lateral(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    v=p[:,6]-p[:,12]
    v/=np.linalg.norm(v,axis=1)[:,None]
    dy=np.diff(p.mean(1),axis=0)
    return np.r_[0.,np.cumsum(dy[:,1]-(v[:-1]*dy).sum(1)*v[:-1,1])]

rows=[]
for r in np.load(DEST/'axial_prefix.npy'):
    arm,s,i,b,a,j,xyz,t=r[:8]
    x,_=read(r[1:6],ARMS[0])
    y,cut=read(r[1:6],ARMS[arm+1])
    assert cut<=t<=xyz and np.flatnonzero((x[:,:39]!=y[:,:39]).any(1))[0]==xyz
    u,v=phase(x,t),phase(y,t)
    delta=lateral(y)-lateral(x)
    assert delta[t-1]==0
    dy=delta[[t+999,min(19999,t+4999),19999]]
    rows.append((arm,s,u if u==v else 'mixed',v,dy,t,(2*j-1)*(1 if a==b else -1)/12,a,
                 np.array_equal(x[:t,39:44],y[:t,39:44]),r[9],r[11]))
print('phase',Counter((r[2],r[3],r[8]) for r in rows))
for m in (0,1):
    z=[r for r in rows if r[0]==m]
    for phase_name in ('all','none','mixed','expired','done','active','A5','A4','A3','A2'):
        g=[r for r in z if phase_name=='all' or phase_name==r[2] or (phase_name=='active' and r[2].startswith('A'))]
        if not g:continue
        five=[abs(r[4][1]) for r in g if r[5]<=15000]
        print(m,phase_name,len(g),Counter(r[1] for r in g),'med t',np.median([r[5] for r in g]),
              '1/end',np.round(np.median([abs(r[4][[0,2]]) for r in g],0),3),
              '5s',len(five),round(np.median(five),3) if five else None,
              'contrast',np.round([sum(r[4][2]*r[6] for r in g if r[7]==a) for a in range(2)],3),
              'forward,pdm',sum(r[9] for r in g),sum(r[10] for r in g))
