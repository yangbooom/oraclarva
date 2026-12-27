"""A1 phase of physical resweeps, balancing repetitions within seed."""
from mbe_accept import ROOT,np,json,load_trace


def phase(t,events):
    j=np.searchsorted(events,t,side='right')
    if not 0<j<len(events):
        return None
    return float((t-events[j-1])/(events[j]-events[j-1]))


if __name__=='__main__':
    axes=json.loads((ROOT/'axes.json').read_text())
    prior=json.loads((ROOT/'accept.json').read_text())
    values={}
    for tag,r in axes.items():
        if r['detected']:
            continue
        s,o,e,odor,tail=tag.split('-',4)
        k,i=map(int,tail.rsplit('-',1))
        key,x,_=load_trace(int(s),o,int(e),i,odor,k)
        assert key==tag
        values[tag]=phase(prior[tag]['finish'],np.flatnonzero(x[:,39]))
    vectors=[]
    for s in range(6):
        a=[v for k,v in values.items() if k.startswith(f'{s}-') and v is not None]
        if a:
            z=np.exp(2j*np.pi*np.array(a)).mean()
            vectors.append(z)
            print(s,len(a),np.angle(z)/(2*np.pi)%1,abs(z))
    if len(vectors)>=5:
        rng=np.random.default_rng(0)
        rot=np.exp(2j*np.pi*rng.random((99999,len(vectors))))
        null=np.abs((rot*vectors).mean(1))
        print('R',abs(np.mean(vectors)),'p',(1+(null>=abs(np.mean(vectors))).sum())/100000)
    (ROOT/'phase.json').write_text(json.dumps(values,indent=2))
