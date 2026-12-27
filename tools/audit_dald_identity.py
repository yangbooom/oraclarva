"""Compare L1 annotations, actual Step 98 row signs, and A1 motor overlap."""
import json
import tarfile
import numpy as np
from map_thoracic_candidate import SOURCE,ROOT,PAIRS
from run_brain_odor_navigation import make_larva,steering_groups,BrainContext
from oraclarva.research_baseline import baseline

DN=('16851577','16950443','16670540','16950798')
PRE=('5904833','5297998')


def main():
    ref=baseline()
    p=ref['parameters']
    ctx=BrainContext.load(ref['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})
    model,_=make_larva(dict(p,seed=0))
    pools=steering_groups(ctx)
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    weights={(e['pre'],e['post']):sum(e['contacts_by_confidence']) for e in graph['edges']}
    with tarfile.open(SOURCE.parents[1]/'l1em-public-snapshot-2026-11-25.tar') as t:
        raw=json.load(t.extractfile('annotations_for_skeletons.json'))
    motors={m.source_node_id.split(':')[1] for m in model.protocol.projection.mappings
            if m.segment_id=='A1'}
    direct={n.split(':')[1] for side in ('left','right')
            for n in model.circuit.level_sources_by_channel['A1',side][0]}
    nets=[ctx.network(s) for s in range(6)]
    for k in DN+PRE+PAIRS['MN4']:
        tags={raw['annotations'][str(v['id'])] for v in raw['skeletons'][k]}
        i=ctx.state['base'].index.get(k)
        labels=[label for label in model.protocol.labels if k in label.split(':')]
        signs=[]
        if i is not None:
            for net in nets:
                sign,=np.unique(np.sign(net.weights.getrow(i).data))
                if sign!=net.signs[i]:
                    raise ValueError('row sign mismatch')
                signs.append(int(sign))
        print(k,cells[k]['name'],cells[k]['sign_evidence'],i,
              [side for side,v in pools.items() if i is not None and i in v],labels,
              ctx.fitted['fitted_free_signs'].get(k),signs,
              sorted(tags & {'mw descending unpaired','mw missing axon','mw A1 neurons paired',
                             'mw left incomplete','mw right incomplete','lv dVNC to T3+A1'}))
        print('A03a5 L/R and MN4 L/R',[weights.get((k,j),0) for j in PRE+PAIRS['MN4']])
        if k in PRE:
            targets={j:w for (a,j),w in weights.items() if a==k and j in motors}
            print('existing A1 targets',len(targets),sum(targets.values()),
                  'direct steering overlap',len(targets.keys() & direct),targets)
    mapping=json.loads((ROOT/'data/validation/step98_thoracic_candidate.json').read_text())
    print('existing candidate intersection',sorted(set(mapping['observed_cells']) & set(DN+PRE+PAIRS['MN4'])))


if __name__=='__main__':
    main()
