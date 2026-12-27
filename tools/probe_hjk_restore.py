"""Frozen joint KC→h,j,k restoration on the indexed B triangle panel."""
from dataclasses import replace
import json
import os
import numpy as np
import indexed_signal as ix

OUT = ix.DEST.parent/'hjk_restore98'
SOURCE = OUT.parent/'crossed_weights98'


def reset(w,kc,mb,cols,initial):
    out = w.copy().tolil()
    target = w[kc][:,mb].toarray()
    target[:,cols] = initial[:,cols]
    rows,js = np.nonzero(target != w[kc][:,mb].toarray())
    for i,j in zip(rows,js,strict=True):
        out[kc[i],mb[j]] = target[i,j]
    out = out.tocsr()
    np.testing.assert_array_equal(out[kc][:,mb].toarray(),target)
    if (w!=out).nnz != len(js):
        raise ValueError('off-target changes')
    return out,len(js)


def balance(x):
    return np.array([((x[s,2,'B+']-x[s,1,'A+'])+(x[s,1,'B+']-x[s,2,'A+']))/2
                     for s in range(6)])


def score(records):
    report = {}
    for name,sign in [('valence',1),('PDM-DN',-1)]:
        def value(row,b):
            if b is None:
                return row[name]
            d = row['bins_hz'][b]
            return d['app']-d['av'] if name=='valence' else d[name]
        report[name] = {}
        for phase,b in [('up',1),('down',2),('full',None)]:
            result = {}
            for arm in ('original','restored'):
                x = {(r['seed'],r['slot'],r['group']):value(r[arm]['triangle'],b)-value(r[arm]['blank'],b)
                     for r in records}
                result[arm] = balance(x)
            result['effect'] = result['original'] - result['restored']
            stats = {}
            for k,v in result.items():
                if b is None:
                    up,down = [np.array(report[name][p][k]['delta']) for p in ('up','down')]
                    np.testing.assert_allclose(v,(up+down)/2,atol=1e-12,rtol=0)
                n = int(sum(v*sign>0))
                stats[k] = dict(delta=v.tolist(),mean=float(v.mean()),n=n,passed=bool(n>=5 and v.mean()*sign>0))
            report[name][phase] = stats
    return report


def main():
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('require PYTHONHASHSEED=0')
    ref,ctx,labels = ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state = ix.learned.cond._S
    kc,mb = state['kc'],state['mbon']
    groups = dict(app=mb[state['app_local']],av=mb[state['av_local']],kc=kc,MDN=ctx.groups['MDN'],
                  forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN'] = ctx.groups['PDM-DN']
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    cols = [i for k in 'hjk' for i in manifest['columns'][k]]
    if len(set(cols))!=8:
        raise ValueError('target mismatch')
    archive = json.loads((ix.DEST/'rows.json').read_text())
    check = {(mode,r['seed'],r['slot'],r['group']):r for mode in ('blank','triangle')
             for r in archive[mode] if r['odor']=='B'}
    records = []
    for s in range(6):
        net = ctx.network(s)
        mats = np.load(SOURCE/f'seed{s}.npz')
        for key,ids in [('kc',kc),('mbon',mb)]:
            if [net.skids[i] for i in ids]!=manifest[key]:
                raise ValueError('ID mismatch')
        np.testing.assert_array_equal(net.weights[kc][:,mb].toarray(),mats['initial'])
        for slot,root in enumerate((ix.FIRST,ix.SECOND),1):
            meta = json.loads((root/'intact/paired'/f'{s}.json').read_text())
            for g in ('A+','B+'):
                key = str(slot)+g[0]
                path = ix.GRAPHS/f'{s}-{slot}-{g}.olb'
                digest = ix.base.digest(path)
                if digest!=manifest['graphs'][s][key] or {t['graph'] for t in meta['trials'] if t['group']==g}!={digest}:
                    raise ValueError('graph mismatch')
                orig = ix.restore(path,net,s)
                np.testing.assert_array_equal(orig.weights[kc][:,mb].toarray(),mats[key])
                weights,n = reset(orig.weights,kc,mb,cols,mats['initial'])
                record = dict(seed=s,slot=slot,group=g,graph=digest,changed=n)
                for arm,network in [('original',orig),('restored',replace(orig,weights=weights))]:
                    record[arm] = {}
                    for mode,odor in [('blank','A'),('triangle','B')]:
                        ids = state['odor_'+odor.lower()]
                        sides = tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                        r = ix.read_snapshot(s,g,'paired',ref['parameters'],groups,network,
                                             receptors=sides,odor=odor,indexed=True,blank=mode=='blank')
                        r.update(odor='B',slot=slot)
                        if arm=='original' and r!=check.pop((mode,s,slot,g)):
                            raise ValueError('reference mismatch')
                        record[arm][mode] = r
                records.append(record)
        print(s,flush=True)
    if check:
        raise ValueError('unused reference rows')
    report = score(records)
    OUT.mkdir(exist_ok=False)
    (OUT/'rows.json').write_text(json.dumps(records))
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print(sum(r['changed'] for r in records),report)


if __name__=='__main__':
    main()
