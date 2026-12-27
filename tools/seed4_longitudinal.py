"""Localize signed X contrast to matched displacements and second wave attempts."""
import json
import numpy as np
from audit_first_heading import ROOT
from score_pregoro import trains

DEST=ROOT/'matched_longitudinal98'


def read(o,g,k):
    with np.load(DEST/f'4-{o}-{g}-{k}.npz') as z:
        x=z['trace']
        assert int(z['gx'])==k*5000
    p=x[:,:39].reshape(-1,13,3)*1e6
    dx=p[:,:,0].mean(1)-p[0,:,0].mean()
    low=int(dx.argmin())
    a5=np.flatnonzero(x[:,43])
    return dict(dx=float(dx[-1]),min_dx=float(dx[low]),min_tick=low,
                rebound=float(dx[-1]-dx[low]),dx12475=float(dx[12475]),
                post12475=(p[-1,[0,6,12],0]-p[12475,[0,6,12],0]).tolist(),
                head=float(p[-1,0,0]-p[0,0,0]),tail=float(p[-1,12,0]-p[0,12,0]),
                A6=np.flatnonzero(x[:,44]).tolist(),A5=a5.tolist(),A1=np.flatnonzero(x[:,39]).tolist(),
                waves=len(trains(x)),casts=np.flatnonzero(x[:,45]).tolist(),
                length11900=float(np.linalg.norm(p[11900,9]-p[11900,10])),
                forward=int(x[:,49].sum()),pdm=int(x[:,50].sum()))


def report():
    data={}
    ref=json.loads((DEST/'report.json').read_text())['metrics']
    for i,o in enumerate(('AB','BA')):
        rows={g:[read(o,g,k) for k in (1,-1)] for g in ('B+','A+','omit')}
        for g,key in [('A+','reciprocal_B'),('omit','reward_vs_blank')]:
            terms=[k*(a['dx']-b['dx']) for k,a,b in zip((1,-1),rows['B+'],rows[g],strict=True)]
            np.testing.assert_allclose(sum(terms),ref[key]['orders'][4][i],rtol=0,atol=1e-9)
            print(o,g,terms,sum(terms))
        data[o]=rows
        for g,rr in rows.items():
            for k,r in zip((1,-1),rr,strict=True):
                print(o,g,k,round(r['dx'],2),r['min_tick'],round(r['rebound'],2),r['A5'],r['waves'])
    for key in ('reciprocal_B','reward_vs_blank'):
        print(key,'without seed 4',np.mean(np.delete(ref[key]['seed'],4)))
    (DEST/'seed4_motor.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    report()
