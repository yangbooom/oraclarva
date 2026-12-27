"""Recompute each endpoint, motion component and first divergence from both traces."""
import json
import numpy as np
from hjk_movement import DEST, ix, components, first, report


def audit():
    for s in range(6):
        rows=json.loads((DEST/f'{s}.json').read_text())
        if len(rows)!=8 or any(r['seed']!=s for r in rows):
            raise ValueError('incomplete seed')
        for r in rows:
            i,g,k=r['slot'],r['group'],r['sign']
            orig=(ix.FIRST,ix.SECOND)[i-1]/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz'
            with np.load(orig) as a, np.load(DEST/f'{s}-{i}-{g}-{k}.npz') as b:
                old,x=a['trace'],b['trace']
            if x.shape!=(20000,46) or not np.isin(x[:,39:],(0,1)).all():
                raise ValueError('bad trajectory')
            if components(old)!=r['original'] or components(x)!=r['restored']:
                raise ValueError('bad components')
            if first((old[:,:39]!=x[:,:39]).any(1))!=r['first_ms']:
                raise ValueError('bad timing')
    result=report()
    if result!=json.loads((DEST/'report.json').read_text()) or result['changes']!=3155:
        raise ValueError('inconsistent graph intervention')
    for k,values in result['scores'].items():
        v=np.array(values['effect'])
        print(k,round(np.mean(values['original']),4),round(np.mean(values['restored']),4),
              round(v.mean(),4),int(sum(v>0)),int(sum(v<0)))
    for arm in ('original','restored','effect'):
        np.testing.assert_allclose(sum(np.array(result['scores'][k][arm])
                                       for k in ('forward','backward','lateral')),
                                   result['scores']['center'][arm],atol=1e-8,rtol=0)


if __name__=='__main__':
    audit()
