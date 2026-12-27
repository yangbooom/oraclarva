"""Validate matched design and report sensitivity across retrieval noise controls."""
import json
import statistics
from counter_movement import order, scores


def audit(paths):
    reference = {}
    result = {}
    for path in paths:
        values = scores(path)
        for seed in range(6):
            rows = json.loads((path/f'{seed}.json').read_text())['rows']
            for r in rows:
                k = seed,r['group'],r['odor'],r['sign']
                receptors = (r['left'],r['right'])
                if reference.setdefault(k,receptors) != receptors:
                    raise ValueError('changed receptors')
        r = [values[s]['reciprocal_um'] for s in range(6)]
        result[path.name] = dict(reciprocal=r, mean=statistics.mean(r),
                                 positive=sum(v>0 for v in r),
                                 both_positive=sum(v['A']>0 and v['B']>0 for v in values.values()),
                                 zero=sum(v==0 for v in r),
                                 leave_one_out=[statistics.mean(r[:i]+r[i+1:]) for i in range(6)])
    return result


if __name__ == '__main__':
    paths = [order.DEST,order.DEST.parent/'counter_movement98',order.DEST.parent/'thin_movement98']
    print(json.dumps(audit(paths),indent=2))
