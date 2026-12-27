"""First-spike upper bound for direct projections under the brain LIF convention."""
import json
import subprocess
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import lfilter
from steering_cells import DEST,ROOT,build,verify,BrainContext,baseline,verify_counts
from map_thoracic_candidate import PAIRS,SOURCE


def upper(impulses):
    # All arrivals share one delay. Measure bins relative to the delayed clock.
    # Current and preceding bins may overlap at their boundary. Each older bin
    # decays at least 10 more ticks. Voltage is a convex average of g and v.
    if not np.isfinite(impulses).all() or np.any(impulses<0):
        raise ValueError('expected nonnegative drive')
    previous=lfilter([1.],[1.,-np.exp(-.2)],impulses,axis=0)
    g=impulses.copy()
    g[1:]+=previous[:-1]
    return g.max(axis=0)


def main():
    ref=baseline()
    p=ref['parameters']
    ctx=BrainContext.load(ref['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})
    graph=json.loads(SOURCE.read_text())
    index=ctx.state['base'].index
    targets=sum(PAIRS.values(),())+('5904833','5297998')
    with np.load(DEST/'cells_0.npz') as z:
        sources=z['ids'].tolist()
    edges=[(e['pre'],e['post'],sum(e['contacts_by_confidence'])) for e in graph['edges']
           if e['post'] in targets and e['pre'] in index]
    sources+=sorted({a for a,_,_ in edges}-set(sources))
    weights=np.zeros((len(sources),len(targets)))
    for a,b,n in edges:
        weights[sources.index(a),targets.index(b)]+=ctx.fit.W_BASE*ctx.scale[index[a]]*n
    raw=' '.join(str(index[k]) for k in sources).encode()
    def run(s):
        folder=ROOT/f'data/local/research98/seed{s}'
        if verify(folder)['seed']!=s:
            raise ValueError('incorrect seed')
        out=subprocess.check_output([exe,folder,str(len(sources))],input=raw)
        x=np.frombuffer(out,np.int64).reshape(40000,len(sources)+5)
        with np.load(DEST/f'{s}_11.npz') as z,np.load(DEST/f'cells_{s}.npz') as old:
            np.testing.assert_array_equal(verify_counts(x[:,:97],z['x']),old['counts'])
            np.testing.assert_array_equal(old['ids'],sources[:92])
        drive=x[:,5:]@weights
        # Include a silent trailing bin for the last pending impulses.
        return upper(np.vstack([drive,np.zeros(len(targets))])).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='steering_cells')
        with ThreadPoolExecutor(2) as pool:
            rows=list(pool.map(run,range(6)))
    print(len(edges),sum(n for _,_,n in edges),np.max(rows,axis=0))
    (DEST/'thoracic_bound.json').write_text(json.dumps(dict(edges=edges,targets=targets,bounds=rows),indent=2))


if __name__=='__main__':
    main()
