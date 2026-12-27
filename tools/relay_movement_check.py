"""Audit common histories and actually re-run any divergent or Pair1-active trial."""
from matched_longitudinal import (DEST as BASE,SOURCE,ORDERS,ARMS,prepare,ix,graph_for,np,json,
    ThreadPoolExecutor,Path,tempfile,subprocess,shutil)
from verify_matched_movement import paired,stats
from relay_crawl import apply_relay

DEST=BASE.parent/'relay_movement_check98'


def run(probe,exe,folder,s):
    rows=[]
    source=ix.base.ROOT/f'data/local/research98/seed{s}'
    for o in ORDERS:
        for a in ARMS:
            shutil.copyfile(graph_for(s,o,a),folder/'brain.olb')
            for k in (-1,1):
                name=f'{s}-{o}-{a}-{k}.npz'
                with np.load(BASE/name) as z:
                    assert z['graph'].item()==ix.base.digest(folder/'brain.olb')
                    assert z['channels'].item()==ix.base.digest(folder/'brain.orn')
                    x=z['trace']
                with np.load(BASE/('axial-'+name)) as z:
                    assert z['names'][4]=='pair1'
                    active=bool(z['events'][:,4].any())
                diff=int(subprocess.check_output([probe,source,folder],input=x.tobytes()))
                assert -1<=diff<20000
                rerun=active or diff>=0
                y=x
                if rerun:
                    raw=subprocess.check_output([exe,folder,str(k*ix.base.d.GRADIENT)])
                    y=np.frombuffer(raw,np.float64).reshape(20000,53)
                    assert np.isfinite(y).all()
                    n=20000 if diff<0 else diff
                    np.testing.assert_array_equal(x[:n,:39],y[:n,:39])
                    np.savez_compressed(DEST/name,trace=y)
                rows.append(dict(seed=s,order=o,arm=a,sign=k,active=active,first=diff,
                    rerun=rerun,exact=bool(np.array_equal(x,y)) if rerun else None,
                    center=float(y[-1,:39:3].mean()*1e6)))
    print(s,sum(r['rerun'] for r in rows),flush=True)
    return rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        sub=root/'prefix'
        sub.mkdir()
        probe=ix.base.build(sub,driver='relay_prefix')
        exe=ix.base.build(root,counter=True,thin=True,driver='longitudinal_probe')
        with ThreadPoolExecutor(4) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                apply_relay(folder)
                jobs.append(pool.submit(run,probe,exe,folder,s))
            rows=[r for job in jobs for r in job.result()]
    values={(r['seed'],r['order'],r['arm'],r['sign']):r['center'] for r in rows}
    result={k:stats(v) for k,v in paired(values).items()}
    print('divergent',sum(r['first']>=0 for r in rows),'identical full runs',sum(r['exact'] is True for r in rows))
    print({k:v['mean'] for k,v in result.items()})
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,result=result),indent=2))
