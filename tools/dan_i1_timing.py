"""Continuous timing diagnostic with the Step 98 plasticity rule."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import numpy as np
import indexed_signal as ix
from oraclarva.brain_sim import BrainStepper,Plasticity

DEST=ix.DEST.parent/'dan_i1_timing98'
ARMS={'forward':-10,'backward':30,'unpaired':240,'adjacent':-30,'off':-10,'no_dan':-10}
SKIDS=('7057894','6611894')


def schedule(arm):
    onset=240+ARMS[arm]
    edges=sorted({0,720,240,270,271,272,*[240+lag+d for lag in ARMS.values() for d in (0,30)]})
    for start,end in zip(edges,edges[1:]):
        active=any(240+lag<=start<270+lag for lag in ARMS.values())
        odor=150. if onset<=start<onset+30 else 0.
        dan=150. if arm!='no_dan' and 240<=start<270 else 0.
        yield start,end,active,odor,dan


def readout(seed,trained,ref,state,labels):
    mb=state['mbon']
    groups=dict(app=mb[state['app_local']],av=mb[state['av_local']])
    result={}
    for odor in 'AB':
        ids=state['odor_'+odor.lower()]
        sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
        values=[]
        for blank in (True,False):
            r=ix.read_snapshot(seed,'B+','paired',ref['parameters'],groups,trained,
                receptors=sides,odor=odor,indexed=True,square=True,blank=blank)
            values.append(r['valence'])
        result[odor]=values[1]-values[0]
    return result


def trial(s,arm,ctx,ref,state,labels):
    net=ctx.network(s)
    cells=net.ids(SKIDS)
    dan=state['dan']
    local=np.array([np.flatnonzero(dan==i).item() for i in cells])
    targets=np.flatnonzero(state['modulation'][local].sum(0)>0)
    assert len(targets)>0 and len(state['odor_b'])==6
    p=Plasticity(state['kc'],state['mbon'],dan,state['modulation'],eta=ix.base.d.ETA,
                 da_threshold=ix.base.d.THRESHOLD,learn=arm!='off')
    brain=BrainStepper(p.attach(net),seed=s,plasticity=p,background_hz=ctx.background_hz,
                       background_weight_mv=ctx.background_mv)
    initial=p.km.copy()
    def mass():
        return float(np.abs(p.km[:,targets]).sum())
    records=[]
    snapshots=[initial]
    for cycle in range(3):
        for start,end,active,odor,drive in schedule(arm):
            rates={int(i):odor for i in state['odor_b']} if active else {}
            if 240<=start<270:
                rates.update({int(i):drive for i in cells})
            duration=(end-start)*1000
            step=10 if 240<=start<272 else duration
            before=mass()
            spikes=np.zeros(2,dtype=np.int64)
            trace_max=np.zeros(2)
            above=np.zeros(2,dtype=np.int64)
            for _ in range(duration//step):
                spikes+=brain.advance(step,rates)[cells]
                tr=brain.state[-1][local]
                trace_max=np.maximum(trace_max,tr)
                above+=tr>p.da_threshold
            assert brain.step==(720*cycle+end)*10000
            records.append(dict(cycle=cycle,start=start,end=end,step_ms=step,
                                spikes=spikes.tolist(),peak_sampled=trace_max.tolist(),above=above.tolist(),
                                loss=before-mass(),bg=hashlib.sha256(brain.state[4].tobytes()).hexdigest()))
        snapshots.append(p.km.copy())
        print(s,arm,cycle,flush=True)
    if arm=='off':
        np.testing.assert_array_equal(initial,p.km)
    assert np.all(np.abs(p.km)<=np.abs(initial))
    trained=p.bake(brain.network)
    result=readout(s,trained,ref,state,labels)
    np.savez_compressed(DEST/f'{s}_{arm}.npz',weights=np.stack(snapshots),targets=targets)
    report=dict(seed=s,arm=arm,readout=result,records=records)
    (DEST/f'{s}_{arm}.json').write_text(json.dumps(report))


def run(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    for arm in ARMS:
        if not (DEST/f'{s}_{arm}.json').exists():
            trial(s,arm,ctx,ref,state,labels)


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,range(6)))
