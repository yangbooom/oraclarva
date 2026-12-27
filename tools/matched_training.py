"""Keep odor and spontaneous event draws paired across the two sugar windows."""
from concurrent.futures import ProcessPoolExecutor
import os
import json
import numpy as np
import indexed_signal as ix

OUT=ix.DEST.parent/'matched_training98'
NAMES=['valence','forward','PDM-DN','left','right']


def train(s,omit=False):
    out=OUT/"omission" if omit else OUT
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    net=ctx.network(s)
    groups=dict(app=state['mbon'][state['app_local']],av=state['mbon'][state['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    rows=[]
    for l in (1,2):
        for g in ('A+','B+'):
            trained,n=ix.base.d.train_memory(net,ctx,state,s,g,'paired',second=l==2,match_draws=True,omit_sugar=omit)
            graph=out/f'{s}-{l}-{g}.olb'
            ix.base.export_graph(graph,trained,ctx.background_hz,ctx.background_mv,s)
            restored=ix.restore(graph,net,s)
            assert (restored.weights!=trained.weights).nnz==0
            blank=ix.read_snapshot(s,g,'paired',ref['parameters'],groups,restored,indexed=True,blank=True)
            for odor in 'AB':
                ids=state['odor_'+odor.lower()]
                sides=tuple(np.sort(ids[labels[ids]%4==bit]) for bit in (1,2))
                for mode in ('square','triangle'):
                    r=ix.read_snapshot(s,g,'paired',ref['parameters'],groups,restored,
                        receptors=sides,odor=odor,indexed=True,square=mode=='square')
                    rows.append(dict(seed=s,slot=l,group=g,mode=mode,odor=odor,changed=n,
                                     graph=ix.base.digest(graph),**{k:r[k]-blank[k] for k in NAMES}))
    (out/f'{s}.json').write_text(json.dumps(rows))
    print('matched',s,flush=True)


def score():
    old=json.loads((ix.DEST/'rows.json').read_text())
    rows=[r for s in range(6) for r in json.loads((OUT/f'{s}.json').read_text())]
    report={}
    for mode in ('square','triangle'):
        for name,records in [('original',old[mode+'_net']),('matched',[r for r in rows if r['mode']==mode])]:
            stats=ix.summarize(records,NAMES)
            report[mode+'_'+name]=stats
            for key in NAMES[:3]:
                m=stats[key]
                reverse=[sum(np.array(m['AB'+o]['delta'])*m['BA'+o]['delta']<0) for o in 'AB']
                print(mode,name,key,'reversals A B',*reverse,'means A B',*[round(m[o]['mean'],4) for o in 'AB'],
                      'pos A B',*[m[o]['positive'] for o in 'AB'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train,range(6)))
    score()
