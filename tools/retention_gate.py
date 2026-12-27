"""Measure endogenous DAN gate openings without changing any training input."""
from matched_retention import (OUT,ORDERS,ix,np,restore,tempfile,Path,schedule,
                               product,ProcessPoolExecutor,os)
from oraclarva import brain_sim
from unittest.mock import patch
import json
from retention_support import support


def aggregate(peak,count,target):
    if (peak.shape!=count.shape or peak.ndim!=2 or target.shape!=(peak.shape[1],)
            or not target.any() or not np.isfinite(peak).all() or not np.isfinite(count).all()
            or (count<0).any() or not np.array_equal(peak>8,count>0)):
        raise ValueError('invalid gate recording')
    return [float(peak[:,target].max()),int(count[:,target].sum()),
            int((count[:,target].sum(0)>0).sum())]


def run(s):
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    dk,dm=[net.contacts[st['dan']][:,st[k]].toarray() for k in ('kc','mbon')]
    records=[]
    kernel=brain_sim._run_kernel
    assert ix.base.d.THRESHOLD==8
    with tempfile.TemporaryDirectory() as tmp:
        for o,g in product(ORDERS,('A+','B+')):
            p,stripped,digest=restore(s,o,g,net,ctx,st,Path(tmp)/'graph.olb')
            target=(p.modulation[:,np.any(p.km!=0,axis=0)]>0).any(1)
            with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                assert str(z['graph'])==digest
                np.testing.assert_array_equal(z['retained'],p.km)
                for arm in (*ORDERS,'rest'):
                    p.km[:]=z['retained']
                    measures=np.zeros((3,3,len(target)))
                    overlap=[]
                    for i in range(3):
                        before=np.abs(p.km)
                        connected=(p.modulation>0)@(before.T!=0)
                        def observe(*args):
                            return kernel(*args,gate_probe=(measures[i],connected))
                        with patch.object(brain_sim,'_run_kernel',observe):
                            ix.base.d.cond.simulate(stripped,10000.,seed=s*100+31+i,plasticity=p,
                                background_hz=ctx.background_hz,background_weight_mv=ctx.background_mv,
                                **schedule(st,o if arm=='rest' else arm,rest=arm=='rest'))
                        np.testing.assert_array_equal(before!=0,p.km!=0)
                        active=measures[i,1]>0
                        overlap.append(support(dk[active],dm[active],before-np.abs(p.km)))
                    np.testing.assert_array_equal(z[arm],p.km)
                    np.testing.assert_allclose(sum(x[2] for x in overlap),
                                               (np.abs(z['retained'])-np.abs(p.km)).sum(),
                                               atol=1e-12,rtol=1e-12)
                    stats=aggregate(measures[:,0],measures[:,1],target)
                    records.append(dict(seed=s,order=o,group=g,arm=arm,stats=stats,
                                        changed=int(np.count_nonzero(z['retained']!=p.km)),
                                        data=measures.tolist(),target=target.tolist(),overlap=overlap))
    print(s,[(r['arm'],round(r['stats'][0],2),r['changed']) for r in records],flush=True)
    return records


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with ProcessPoolExecutor(6) as pool:
        rows=sum(pool.map(run,range(6)),[])
    tmp=OUT/'gate.partial.json'
    tmp.write_text(json.dumps(rows))
    tmp.replace(OUT/'gate.json')
    from score_retention_gate import score
    summary=score(rows)
    (OUT/'gate_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
