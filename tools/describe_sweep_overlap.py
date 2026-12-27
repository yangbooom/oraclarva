"""Within-trial descriptive differences, separate from the matched EL test."""
import json
from statistics import median
from audit_bilateral import DEST


def difference(rows):
    def subset(overlap):
        return [r for r in rows if (r['kind']=='overlap')==overlap and r['asym'] is not None]
    during,other=subset(True),subset(False)
    if not during or not other:
        return None
    result=dict(during=len(during),other=len(other))
    for key in ('asym','tail','period'):
        result[key]=median(r[key] for r in during)-median(r[key] for r in other)
    return result


if __name__=='__main__':
    records=json.loads((DEST/'report.json').read_text())['records']
    rows=[]
    for r in records:
        diff=difference(r['rows'])
        if diff is not None:
            rows.append(dict(seed=r['seed'],sign=r['sign'],**diff))
    (DEST/'overlap.json').write_text(json.dumps(rows,indent=2))
    for sign in (1,-1):
        pairs=[r for r in rows if r['sign']==sign]
        print(sign,len(pairs),sum(r['asym']>0 for r in pairs),sum(r['tail']<0 for r in pairs),
              sum(r['asym']>0 and r['tail']<0 for r in pairs))
    print(rows)
