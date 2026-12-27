"""Uniform-subtracted square and dynamic neural readouts of crossed conditioning."""
from dataclasses import replace
import json
import os
import struct
import numpy as np
from scipy.sparse import csr_matrix
from probe_cross_square import FIRST, SECOND, DEST as GRAPHS, base, learned, read_snapshot, setup, summarize

DEST = FIRST.parent/'indexed_signal98'


def restore(path,net,seed):
    raw = path.read_bytes()
    tag,n,edges,s,_,_ = struct.unpack_from('<8sIIIdd',raw)
    if (tag,n,s)!=(b'OLBRAIN1',len(net.skids),seed) or len(raw)!=36+4*(n+1)+10*edges+8*n:
        raise ValueError('invalid graph')
    start = 36+4*(n+1)
    offsets = np.frombuffer(raw,'<u4',n+1,36)
    ids = np.frombuffer(raw,'<u2',edges,start)
    weights = np.frombuffer(raw,'<f8',edges,start+2*edges)
    return replace(net,weights=csr_matrix((weights,ids,offsets),shape=(n,n)))


def main():
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('require PYTHONHASHSEED=0')
    ref,ctx,labels = base.d.load_reference()
    setup(ref['fit'],ref['parameters'])
    state = learned.cond._S
    groups = dict(app=state['mbon'][state['app_local']],av=state['mbon'][state['av_local']],
                  kc=state['kc'],MDN=ctx.groups['MDN'],forward=ctx.groups['dVNC_to_A8_A9'],
                  **learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    names = [*groups,'valence']
    DEST.mkdir(exist_ok=True)
    rows = {key:[] for key in ('blank','square','triangle','square_net','triangle_net')}
    for seed in range(6):
        for slot,root in enumerate((FIRST,SECOND),1):
            meta=json.loads((root/'intact/paired'/f'{seed}.json').read_text())
            for group in ('A+','B+'):
                path=GRAPHS/f'{seed}-{slot}-{group}.olb'
                if {r['graph'] for r in meta['trials'] if r['group']==group}!={base.digest(path)}:
                    raise ValueError('graph mismatch')
                net=restore(path,ctx.network(seed),seed)
                for odor in 'AB':
                    ids=state['odor_'+odor.lower()]
                    sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                    for mode in ('blank','square','triangle'):
                        if mode=='blank' and odor=='B':
                            r=dict(rows['blank'][-1],odor='B')
                        else:
                            r=read_snapshot(seed,group,'paired',ref['parameters'],groups,net,
                                            receptors=sides,odor=odor,indexed=True,
                                            square=mode=='square',blank=mode=='blank')
                            r.update(odor=odor,slot=slot)
                        rows[mode].append(r)
                        if mode!='blank':
                            delta={k:r[k]-rows['blank'][-1][k] for k in names}
                            rows[mode+'_net'].append(dict(r,**delta))
            print(seed,slot,flush=True)
    stats={key:summarize(v,names) for key,v in rows.items()}
    for mode in ('square','triangle'):
        for k in names:
            np.testing.assert_allclose(stats[mode][k]['combined']['delta'],
                                       stats[mode+'_net'][k]['combined']['delta'],atol=1e-12,rtol=0)
    (DEST/'rows.json').write_text(json.dumps(rows))
    (DEST/'report.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
