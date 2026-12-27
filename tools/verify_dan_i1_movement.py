"""Independently reconstruct the graphs and check all 36 movement traces."""
from dan_i1_movement import (ARMS,DEST,OUT,ix,np,json,tempfile,Path,components,classify,assess)
from dataclasses import replace
from score_pregoro import trains


def verify(folder,onset=False,sensor=False):
    dest=OUT.parent/"dan_i1_onset98" if onset else OUT
    if sensor:
        assert onset
        base=json.loads((dest/'verified.json').read_text())
        dest=OUT.parent/'dan_i1_sensor98'
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    kc,mb=st['kc'],st['mbon']
    rows=[]
    for s in range(6):
        expected={t['channels'] for root in (ix.FIRST,ix.SECOND)
                  for t in json.loads((root/'intact/paired'/f'{s}.json').read_text())['trials']
                  if t['odor']=='B'}
        net=ctx.network(s)
        hashes={}
        for a in ARMS:
            with np.load(DEST/f'{s}_{a}.npz') as z:
                initial,trained=z['weights'][[0,3]]
            np.testing.assert_array_equal(net.weights[kc][:,mb].toarray(),initial)
            w=net.weights.tolil(copy=True)
            w[np.ix_(kc,mb)]=trained
            graph=folder/'test.olb'
            ix.base.export_graph(graph,replace(net,weights=w.tocsr()),ctx.background_hz,ctx.background_mv,s)
            hashes[a]=ix.base.digest(graph)
        for r in json.loads((dest/f'{s}.json').read_text()):
            k,a=r['sign'],r['arm']
            assert r['seed']==s and expected=={r['channels']} and hashes[a]==r['graph']
            with np.load(dest/f'{s}-{a}-{k}.npz') as z:
                full=z['trace']
                x=full[:,:46]
            if onset:
                assert full.shape==(20000,53) and np.isfinite(full).all()
                with np.load(OUT/f'{s}-{a}-{k}.npz') as original:
                    np.testing.assert_array_equal(x[:1000],original['trace'][:1000])
                np.testing.assert_array_equal(x[:,45],full[:,51:].any(1))
            if sensor:
                source,=[old for old in base['rows'] if (old['seed'],old['arm'],old['sign'])==(s,a,k)]
                assert all(source[key]==r[key] for key in ('channels','graph'))
                with np.load(OUT.parent/'dan_i1_onset98'/f'{s}-{a}-{k}.npz') as z:
                    np.testing.assert_array_equal(full[:1000],z['trace'][:1000])
            assert np.isin(x[:,39:],[0,1]).all()
            assert components(x)==r['metrics'] and classify(x,k)==r['heading']
            rows.append(dict(r,waves=len(trains(x))))
    result=assess(rows)
    for s in range(6):
        panel=[r for r in rows if r['seed']==s]
        print(s,'cast',sum(r['heading']['cast_tick'] is not None for r in panel),
              'waves',[r['waves'] for r in panel])
    assert result==json.loads((dest/'report.json').read_text())
    for a in ARMS:
        panel=[r for r in rows if r['arm']==a]
        print(a,np.mean(result['mirror'][a]),sum(r['waves'] for r in panel),
              [sum(r['heading'][key]==1 for r in panel) for key in ('first5','center')])
    for a in ARMS[:2]:
        print(a,np.mean(result[a]),sum(v>0 for v in result[a]))
    if sensor:
        delta=np.array(result['forward'])-np.array(base['result']['forward'])
        print('F-U change',delta,delta.mean(),(delta>0).sum(),bool((delta>0).sum()>=5 and delta.mean()>0))
    (dest/'verified.json').write_text(json.dumps(dict(rows=rows,result=result),indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument('--onset',action='store_true')
        parser.add_argument('--sensor',action='store_true')
        args=parser.parse_args()
        verify(Path(tmp),args.onset or args.sensor,args.sensor)
