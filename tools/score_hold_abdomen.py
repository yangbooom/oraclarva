"""Test whether copy into directly recruited A2 differs from A3–A6."""
from hold_regions import ABDOMEN,DEST,OUT,unique,remove,graph_for,ix,np,json,sha256
from score_hold_regions import outcome,fraction,sample,head_sweeps


def assess(k,prior,origin):
    tag='-'.join(map(str,k))
    s,o,a,_=k
    with np.load(OUT/f'{tag}_00.npz') as z:
        ref=z['trace']
    t=head_sweeps(sample(ref))[1][0]
    src=ix.base.ROOT/f'data/local/research98/seed{s}/cast.hold'
    result={}
    for region in ABDOMEN:
        with np.load(DEST/f'{tag}_{region}.npz') as z:
            assert z['graph'].item()==ix.base.digest(graph_for(s,o,a))
            assert z['hold'].item()==sha256(remove(src.read_text(),region).encode()).hexdigest()
            assert z['history'].item()==sha256(ref[:,53:].copy()).hexdigest()
            x=z['trace']
        np.testing.assert_array_equal(x[:,46:],ref[:,46:])
        result[region]=outcome(x,t)
        path=DEST/f'{tag}_abdomen.npz' if region=='a2' else DEST/'origin'/f'{tag}_0.npz'
        with np.load(path) as z:
            y=z['trace']
        result[region]['exact']=np.array_equal(x,y)
        diff=np.flatnonzero((x!=y).any(1))
        result[region]['first']=int(diff[0]) if len(diff) else None
    record=prior[tag]
    result['fraction']=fraction(record['original']['bend'],record['abdomen']['bend'],result['a2']['bend'])
    result['delta']=result['a3_a6']['bend']-origin[tag]['intact']['off']['bend']
    return result


if __name__=='__main__':
    prior=json.loads((DEST/'report.json').read_text())
    origin=json.loads((DEST/'origin/report.json').read_text())
    rows={'-'.join(map(str,k)):assess(k,prior,origin) for k in unique()}
    for tag,r in rows.items():
        print(tag,r['fraction'],r['delta'],[(r[n]['first'],r[n]['rear']) for n in ABDOMEN])
    (DEST/'abdominal.json').write_text(json.dumps(rows,indent=2))
