"""Check graph identity, controls, onset scoring and gradient pairs for both assays."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from score_odor_onset import ROOT,DEST,analyze
from audit_first_heading import classify


def check():
    summary={}
    for folder,weak in [(DEST,False),(ROOT/'weak_onset98',True)]:
        rows=analyze(short=True,weak=weak)
        scored=json.loads((folder/'short_driver.json').read_text())
        if len(scored)!=24:
            raise ValueError('incomplete factorial')
        for r,t in zip(rows,scored,strict=True):
            if any(t[k]!=v for k,v in r.items()) or (t['driver'] is None)!=(t['xyz'] is None):
                raise ValueError('panel disagreement')
        summary[folder.name]=dict(short_driver=Counter(t['driver'] or 'unchanged' for t in scored),
                                  saturation_ms=sum(x['saturated_ms'] for r in rows for x in r['trials']),
                                  short_dn=sum(r['dn'] is not None for r in rows),
                                  short_direction=Counter(r['outcome'] for r in rows))
    endpoints=json.loads((DEST/'report.json').read_text())
    if len(endpoints)!=48:
        raise ValueError('incomplete endpoint panel')
    yy={}
    for r in endpoints:
        s,l,g,k=(r[j] for j in ('seed','slot','group','sign'))
        tag=f'{s}-{l}-{g}'
        digest=sha256((ROOT/f'cross_square98/{tag}.olb').read_bytes()).hexdigest()
        with np.load(DEST/f'{tag}-{k}.npz') as a,np.load(ROOT/f'weak_onset98/{tag}-{k}.npz') as b:
            assert str(a['graph'])==str(b['graph'])==digest
            np.testing.assert_array_equal(a['trace'][:1000],b['trace'][:1000])
            assert classify(a['trace'][:,:46],k)==r['onset']
        yy[s,l,g,k]=[k*r[h]['y_um'] for h in ('baseline','onset')]
    scores=np.array([sum((np.array(yy[s,l,'B+',k])-yy[s,l,'A+',k])/2
                         for l in (1,2) for k in (-1,1)) for s in range(6)])
    ref=json.loads((ROOT/'indexed_second98/report.json').read_text())['B']['values']
    np.testing.assert_allclose(scores[:,0],ref,atol=1e-10,rtol=0.)
    summary['B_um']=scores.tolist()
    summary['mean']=scores.mean(0).tolist()
    return summary


if __name__=='__main__':
    result=check()
    print(result)
    (DEST/'verification.json').write_text(json.dumps(result,indent=2))
