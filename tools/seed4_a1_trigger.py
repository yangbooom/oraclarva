"""Static upper bound and archived physical support for A2 sensory input to A1."""
from relay_sensor_phase import ceiling,ROOT,np,Path
from itertools import product

folder=Path(__file__).resolve().parents[1]/'data/local/research98/seed4'
cfg=(folder/'axial.feedback').read_text().splitlines()
width=np.fromstring(cfg[0],sep=' ')
assert [s for s in (folder/'axial').read_text().splitlines() if s.startswith('synapse ') and s.split()[2]=='13' and 'excitatory' in s]==['synapse 5 13 1.8e-09 excitatory 570']
for t in (5007,5008):
    print(t,ceiling(t))
with np.load(ROOT/'relay_crawl98/seed4.npz') as z:
    y=z['events']
    a1=np.flatnonzero(y[:,13])
    s5=np.flatnonzero(y[:,5])
    np.testing.assert_array_equal(a1,(s5+572)[s5+572<len(y)])
    print('relay',len(a1),a1[:5],s5[:5],np.flatnonzero(y[:,10])[:5])


def wall(p,j,sign):
    v=p[:,j-1,:2]-p[:,j+1,:2]
    n=np.stack([-v[:,1],v[:,0]],1)/np.linalg.norm(v,axis=1)[:,None]
    return p[:,j]+np.c_[n*width[j]*sign,np.zeros(len(v))]


def drive(x):
    p=x[:,:39].reshape(-1,13,3)
    both=[]
    for side in (-1,1):
        L=np.linalg.norm(wall(p,5,side)-wall(p,6,side),axis=1)
        strain=1-L/L[0]
        speed=-np.diff(L,prepend=L[0])*1000/L[0]
        both.append(np.maximum(0,strain-1e-8)*1e8+np.maximum(0,speed)*1000)
    return np.minimum(1,np.minimum(*both))


for d,o,g,cut in product('AB',('AB','BA'),('A+','omit'),(False,True)):
    name=f'4-{o}-{g}--1.npz'
    path=ROOT/'matched_odor_cross98/pair_cut'/f'{d}-{name}' if cut else ROOT/('matched_a98' if d=='A' else 'matched_movement98')/name
    with np.load(path) as z:
        x=z['trace']
    a=np.flatnonzero(x[:,39])
    np.testing.assert_array_equal(a,[5666,10674,15682])
    t=a-572
    v=drive(x)
    print(d,o,g,cut,v[t-1],[np.sum(v[u-173:u]==1) for u in t],np.flatnonzero(x[:,40]))
