"""Compare saved relay events against original Step 98 observable arrays only."""
from run_brain_crawl import ROOT,np
base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
for s in range(6):
    with np.load(base/f'relay_crawl98/seed{s}.npz') as z,np.load(base/f'crawl_v98/seed{s}.npz') as ref:
        for name in ref.files:
            np.testing.assert_array_equal(z[name],ref[name])
        e=z['events']
    def hit(i):return np.flatnonzero(e[:,i])
    print(s,'Pair gate',len(hit(25)),'MDN',len(hit(2)))
    for i in [6,7,8,9]:
        expected=hit(i)+572
        observed=hit(i+8)
        lost=np.setdiff1d(expected[expected<len(e)],observed)
        print(i,len(observed),'lost',lost,'extra',np.setdiff1d(observed,expected))
    if s==1:
        for i in (6,7,8,9,14,15,16,17,20,21,23,25,43):
            v=hit(i)
            print(i,v[(v>=69000)&(v<83000)])
