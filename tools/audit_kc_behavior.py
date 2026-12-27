"""Link archived second-slot KC vectors, aversive MBON depression and motion."""
import json
import tarfile
import numpy as np
from scipy.stats import rankdata
from audit_kc_identity import ROOT,load,similarity


def ranks(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:
        raise ValueError('constant rank variable')
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]


def main():
    counts=load('kc_overlap98',['square','triangle'])
    meta=json.loads((ROOT/'crossed_weights98/manifest.json').read_text())
    with tarfile.open(ROOT.parents[2]/'l1em-public-snapshot-2026-11-25.tar') as archive:
        raw=json.load(archive.extractfile('annotations_for_skeletons.json'))
    av=[j for j,k in enumerate(meta['mbon']) if 'mw MBON subclass_aversive' in
        {raw['annotations'][str(x['id'])] for x in raw['skeletons'][k]}]
    prior={(r['seed'],r['group'],r['odor']):r['av']['q'] for r in
           map(json.loads,(ROOT/'kc_overlap98/trials.jsonl').read_text().splitlines()) if r['kind']=='triangle'}
    receptors=json.loads((ROOT/'pdm_slope98/report.json').read_text())['receptors']
    panel=[]
    for s in range(6):
        trial=json.loads((ROOT/f'order_movement98/{s}.json').read_text())
        y={(r['group'],r['odor'],r['sign']):r['y_um'] for r in trial['rows']}
        if len(y)!=8 or len(trial['rows'])!=8 or trial['seed']!=s:
            raise ValueError('movement cells')
        for r in trial['rows']:
            if [r['left'],r['right']]!=receptors[r['odor']]:
                raise ValueError('ORN mismatch')
        row=[]
        for odor,other in [('A','B'),('B','A')]:
            pair=[]
            for g in (odor+'+',other+'+'):
                v=counts['triangle',s,g,odor]
                i,j=[similarity(v,counts['square',s,g,k])[0] for k in (odor,other)]
                with np.load(ROOT/f'reward_order98/{s}-{g}.npz') as w:
                    before,after=w['naive'][:,av],w['trained'][:,av]
                q=(np.abs(before-after)*v[:,None]).sum()/(np.abs(before)*v[:,None]).sum()
                np.testing.assert_allclose(q,prior[s,g,odor],atol=1e-12,rtol=0)
                pair.append([i-j,q,y[g,odor,1]-y[g,odor,-1]])
            (a,b,c),(d,e,f)=pair
            np.testing.assert_equal(c-f,trial['score'][odor])
            row.append([.5*(a+d),a-d,b-e,c-f])
        panel.append(row)
    x=np.array(panel)
    ref=json.loads((ROOT/'kc_overlap98/report.json').read_text())['av']['scores']['triangle']
    np.testing.assert_allclose(x[:,:,2].mean(1),ref,atol=1e-12,rtol=0)
    for odor,rows in zip('AB',x.transpose(1,0,2),strict=True):
        print(odor,rows.round(6),'mean',rows.mean(0),'positive',(rows>0).sum(0))
        for a,b in [(0,2),(0,3),(2,3)]:
            u,v=rows[:,a],rows[:,b]
            loo=[ranks(np.delete(u,j),np.delete(v,j)) for j in range(6)]
            print(a,b,ranks(u,v),min(loo),max(loo))


if __name__=='__main__':
    main()
