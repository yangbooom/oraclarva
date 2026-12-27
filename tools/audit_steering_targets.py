"""Measure connectivity from the exact Step 98 steering pools to the T3 motif."""
from collections import Counter,defaultdict
import json
from map_thoracic_candidate import PAIRS,SOURCE
from run_brain_odor_navigation import steering_groups,BrainContext
from oraclarva.research_baseline import baseline


def audit():
    ref=baseline()
    p=ref['parameters']
    ctx=BrainContext.load(ref['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})
    ids=ctx.state['base'].skids
    pools={k:[ids[i] for i in v] for k,v in steering_groups(ctx).items()}
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    edges=defaultdict(Counter)
    for e in graph['edges']:
        edges[e['pre']][e['post']]+=sum(e['contacts_by_confidence'])
    report={}
    for side,src in pools.items():
        print(side,len(src))
        for key,pair in PAIRS.items():
            for target in pair:
                direct=[(k,edges[k][target]) for k in src if edges[k][target]]
                paths=[(k,m,n,edges[m][target]) for k in src for m,n in edges[k].items()
                       if n>=2 and edges[m][target]>=2 and not cells[m]['winding_2023']
                       and m!=target]
                report[side,target]=dict(direct=direct,paths=paths)
                if direct or paths:
                    print(cells[target]['name'],direct,len(paths),[(cells[k]['name'],cells[m]['name'],n,v) for k,m,n,v in paths[:3]])
    return pools,report


if __name__=='__main__':
    pools,report=audit()
    out=SOURCE.parents[1]/'runs/control/mujoco_v1/pdm_routes98/steering_targets.json'
    out.write_text(json.dumps(dict(pools=pools,targets={f'{s}_{k}':v for (s,k),v in report.items()}),indent=2))
