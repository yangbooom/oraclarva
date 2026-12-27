"""Exact midpoint decomposition of positive travel, retaining all no-cast trials."""
import json
import numpy as np
from audit_first_heading import ROOT,classify
from indexed_kinematics import components
from matched_propulsion import travel
from reward_body_axis import split as trunk_split

DEST=ROOT/'dan_i1_onset98'
ARMS=('forward','backward','unpaired')


def project(x,k):
    m=travel(x[:,:46],k)
    center,axial,lateral,shape,initial,tail=k*trunk_split(x[:,:39])
    np.testing.assert_allclose(center,axial+lateral+shape+initial,atol=1e-8)
    return dict(length=m['length'],direction=m['alignment'],back=m['back'],side=m['side'],
                total=m['center'],trunk_axial=axial,trunk_side=lateral,shape=shape,tail=tail,
                head=k*x[-1,1]*1e6,mean_y=k*x[1000:,1:39:3].mean()*1e6)


def split(a,b):
    out=dict(distance=(a['length']-b['length'])*(a['direction']+b['direction'])/2,
             orientation=(a['direction']-b['direction'])*(a['length']+b['length'])/2,
             back=a['back']-b['back'],side=a['side']-b['side'])
    np.testing.assert_allclose(sum(out.values()),a['total']-b['total'],atol=1e-8,rtol=0)
    out.update({k:a[k]-b[k] for k in ('trunk_axial','trunk_side','shape','tail','head','mean_y')})
    return dict(out,total=a['total']-b['total'])


def main():
    saved=json.loads((DEST/'verified.json').read_text())
    rows=[]
    for s in range(6):
        for k in (-1,1):
            traces={}
            for a in ARMS:
                with np.load(DEST/f'{s}-{a}-{k}.npz') as z:
                    x=z['trace']
                assert x.shape==(20000,53) and np.isfinite(x).all()
                r,=[r for r in saved['rows'] if (r['seed'],r['arm'],r['sign'])==(s,a,k)]
                assert classify(x[:,:46],k)==r['heading'] and components(x[:,:46])==r['metrics']
                traces[a]=x
            end=min(int(np.argmax(x[:,45])) if x[:,45].any() else len(x) for x in traces.values())
            assert end>1000
            for a,x in traces.items():
                l,r,mdn,f,p=x[1000:end,46:51].mean(0)*1000
                rows.append(dict(seed=s,sign=k,arm=a,end=end,steer=k*(l-r),mdn=mdn,
                                 drive=f,pdm=p,**project(x,k)))
    summary={}
    for a in ARMS:
        arm=[r for r in rows if r['arm']==a]
        print(a,{key:round(float(np.mean([r[key] for r in arm])),3)
                 for key in ('length','direction','steer','drive','pdm','mdn')})
        if a=='unpaired':
            continue
        pairs=[split(x,y) for x,y in zip(arm,[r for r in rows if r['arm']=='unpaired'],strict=True)]
        vals={key:np.array([p[key] for p in pairs]).reshape(6,2).sum(1) for key in pairs[0]}
        np.testing.assert_allclose(vals['total'],saved['result'][a],atol=1e-8)
        print(a,{key:(round(float(v.mean()),3),int((v<0).sum())) for key,v in vals.items()})
        summary[a]={key:v.tolist() for key,v in vals.items()}
    (DEST/'direction.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2))


if __name__=='__main__':
    main()
