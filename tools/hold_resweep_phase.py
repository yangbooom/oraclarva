"""Paired uniform recordings, same-side successive sweeps without a new detector."""
from hashlib import sha256
from mbe_phase_uniform import collect, phase, arc_point, wrap, angle, head_sweeps, d, np, json
from hold_transfer_cut import DEST, extract, cut, ROOT


def measure(p,a1,casts,dt):
    mid=arc_point(p,.5)
    bend=wrap(angle(p[:,0]-mid)-angle(mid-p[:,-1]))
    sweeps=head_sweeps(bend)
    rows=[]
    same=0
    quiet=0
    for (a,b,u),(t,_,v) in zip(sweeps,sweeps[1:]):
        peak=a+int(np.argmax(abs(bend[a:b])))
        detected=((casts>dt*peak)&(casts<dt*t)).any()
        same+=int(u*v>0)
        quiet+=int(not detected)
        if u*v<=0 or detected:
            continue
        rows.append(dict(peak=dt*peak,next=dt*t,phase=phase(dt*t,a1),side=int(np.sign(u))))
    print("sweep,same,quiet,included",len(sweeps),same,quiet,len(rows))
    return rows


def summarize(group):
    zs=[]
    for s,rows in enumerate(group):
        vals=[r['phase'] for r in rows if r['phase'] is not None]
        if vals:
            z=np.mean(np.exp(2j*np.pi*np.array(vals)))
            print(s,len(rows),len(vals),round(np.angle(z)/(2*np.pi)%1,4),round(abs(z),4))
            zs.append(z)
        else:
            print(s,len(rows),0)
    print('total',sum(map(len,group)),sum(r['phase'] is not None for rows in group for r in rows),
          'R',abs(np.mean(zs)) if zs else None,
          'in band',sum(.32<=np.angle(z)/(2*np.pi)%1<=.52 for z in zs))


def main():
    data={k:[] for k in ('original','cut','cut_1ms')}
    for s in range(6):
        with np.load(d.STEP.with_suffix('')/f'seed{s}.npz') as z:
            p=z['nodes_um'].astype(float)
            casts=z['casts']
            orig=measure(p,z['spikes_A1'],casts,10)
            assert [r['phase'] for r in orig]==collect(s)
        with np.load(DEST/f'{s}.npz') as z:
            text=(ROOT/f'data/local/research98/seed{s}/cast.hold').read_text()
            assert z['hold'].item()==sha256(cut(text).encode()).hexdigest()
            x=z['trace']
        nodes,events,waves=extract(x)
        np.testing.assert_array_equal(casts,events)
        data['original'].append(orig)
        data['cut'].append(measure(nodes.astype(float),waves[-1],events,10))
        data['cut_1ms'].append(measure(x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6,waves[-1],events,1))
    for k,g in data.items():
        print(k)
        summarize(g)
    (DEST/'resweep_phase.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
