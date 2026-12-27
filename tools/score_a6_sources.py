"""Aggregate potential components without treating later resets as interventions."""
import json
import numpy as np
from a6_sources import OUT,NAMES


def score(records):
    result={}
    for label in ('original','cut'):
        series=[r[label] for r in records]
        v=np.vstack([r['mv'] for r in series if r['mv']])
        assert np.all(v.sum(1)>=15)
        result[label]=dict(events=len(v),max_error=max(r['error'] for r in series),
            without_component_below_threshold=dict(zip(NAMES,(v.sum(1)[:,None]-v<15).sum(0).tolist())),
            recovery_events=sum(len(r['recovery']) for r in series),
            no_recovery=sum(not r['recovery'] for r in series))
    for seed in (1,5):
        rows=[r for r in records if r['tag'][0]==seed]
        assert len(rows)==8
        stats={}
        for label in ('original','cut'):
            x=np.array([r[label]['at_change'] for r in rows])
            assert not x[:,2].any() and all(not r[label]['recovery'] or
                min(r[label]['recovery'])>r['change'] for r in rows)
            stats[label]=[float(x.sum(1).min()),float(x.sum(1).max())]
        ticks={r['change'] for r in rows}
        assert len(ticks)==1
        result[str(seed)]=dict(tick=ticks.pop(),drive_mv=stats)
    return result


if __name__=='__main__':
    data=json.loads((OUT/'sources.json').read_text())
    assert data['columns']==NAMES and len(data['rows'])==48
    result=score(data['rows'])
    (OUT/'source_summary.json').write_text(json.dumps(result,indent=2))
    print(result)
