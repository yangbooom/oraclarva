"""Untrained uniform-field check at 10 ms archived sampling."""
from mbe_phase import phase
from mbe_accept import ROOT,np,json,arc_point,angle,wrap,head_sweeps
from crawl_alignment_check import d


def collect(s):
    with np.load(d.STEP.with_suffix('')/f'seed{s}.npz') as z:
        xy=z['nodes_um'].astype(float)
        a1=z['spikes_A1']
        casts=z['casts']
    mid=arc_point(xy,.5)
    bend=wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1]))
    sweeps=head_sweeps(bend)
    rows=[]
    for (a,b,u),(t,_,v) in zip(sweeps,sweeps[1:]):
        p=a+int(np.argmax(abs(bend[a:b])))
        if u*v>0 and not ((casts>10*p)&(casts<10*t)).any():
            rows.append(phase(t*10,a1))
    return rows


if __name__=='__main__':
    results=[collect(s) for s in range(6)]
    zs=[]
    for s,row in enumerate(results):
        vals=[v for v in row if v is not None]
        if vals:
            z=np.mean(np.exp(2j*np.pi*np.array(vals)))
            zs.append(z)
            print(s,len(row),len(vals),np.angle(z)/(2*np.pi)%1,abs(z))
    print('R',abs(np.mean(zs)) if zs else None)
    (ROOT/'phase_uniform.json').write_text(json.dumps(results,indent=2))
