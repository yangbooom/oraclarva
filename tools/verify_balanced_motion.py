"""Read terminal 13-node positions directly and check balanced reciprocal contrasts."""
from balanced_motion import OUT,np,json


def main():
    x=np.empty((2,6,2,2,2,2))
    graphs={}
    channels={}
    for key in np.ndindex(x.shape):
        m,s,i,b,a,j=key
        with np.load(OUT/('-'.join(map(str,key))+'.npz')) as z:
            assert z['gy']==(-5000,5000)[j]
            assert graphs.setdefault((m,s,i,b),str(z['graph']))==str(z['graph'])
            assert channels.setdefault((s,a),str(z['channels']))==str(z['channels'])
            trace=z['trace']
            assert trace.shape==(20000,46) and np.isfinite(trace).all()
            x[key]=trace[-1,1:39:3].mean()*1e6
    np.testing.assert_allclose(x,np.load(OUT/'center.npy'),rtol=0,atol=1e-8)
    r=json.loads((OUT/'score.json').read_text())
    v=np.zeros((2,6,2))
    for m,s,i,b,a,j in np.ndindex(x.shape):
        sign=(1 if a==b else -1)*(1 if j else -1)*(1 if not m else -1)
        v[m,s,a]+=sign*x[m,s,i,b,a,j]/2
    np.testing.assert_allclose(v,[w['seed'] for w in r['arms']],rtol=0,atol=1e-8)
    assert r['joint']==(v>0).all((0,2)).sum()
    print(v.round(3),r['joint'])


if __name__=='__main__':
    main()
