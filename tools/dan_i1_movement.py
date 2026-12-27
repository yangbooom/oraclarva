"""Frozen timed memories in intact mirrored B gradients."""
from pathlib import Path
import tempfile
import subprocess
from dan_i1_recall import ARMS,DEST,Plasticity,ix,np,json,os,ProcessPoolExecutor
from hjk_movement import prepare,components
from audit_first_heading import classify

OUT=DEST.parent/'dan_i1_movement98'


def assess(rows):
    keys={(s,a,k) for s in range(6) for a in ARMS for k in (-1,1)}
    d={(r['seed'],r['arm'],r['sign']):r['metrics']['center'] for r in rows}
    if len(rows)!=36 or set(d)!=keys or not np.isfinite(list(d.values())).all():
        raise ValueError('invalid panel')
    mirror={a:np.array([d[s,a,1]-d[s,a,-1] for s in range(6)]) for a in ARMS}
    f,r=[mirror[a]-mirror['unpaired'] for a in ARMS[:2]]
    return dict(mirror={a:v.tolist() for a,v in mirror.items()},forward=f.tolist(),backward=r.tolist(),
                increased=[bool((v>0).sum()>=5 and v.mean()>0) for v in (f,r)],
                reversal=bool(((f>0)&(r<0)).sum()>=5 and f.mean()>0 and r.mean()<0))


def narrow(path):
    parts=path.read_text().split()
    if parts[0]!='OLBODY01' or abs(float(parts[21])-.0845)>1e-12:
        raise ValueError('unexpected sensor geometry')
    parts[21]='0.05'
    path.write_text(' '.join(parts)+'\n')


def run(exe,root,s,onset=False,sensor=False):
    dest=OUT.parent/"dan_i1_onset98" if onset else OUT
    work=root/str(s)
    work.mkdir()
    assert len(list(prepare(work,s)))==8
    if sensor:
        assert onset
        narrow(work/'body.params')
        dest=OUT.parent/'dan_i1_sensor98'
    ctx=ix.learned._C['ctx']
    st=ix.learned.cond._S
    net=ctx.network(s)
    p=Plasticity(st['kc'],st['mbon'],st['dan'],st['modulation'],learn=False)
    stripped=p.attach(net)
    rows=[]
    for arm in ARMS:
        with np.load(DEST/f'{s}_{arm}.npz') as z:
            np.testing.assert_array_equal(p.km_initial,z['weights'][0])
            p.km[:]=z['weights'][3]
        graph=work/'brain.olb'
        ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
        np.testing.assert_array_equal(ix.restore(graph,net,s).weights[st['kc']][:,st['mbon']].toarray(),p.km)
        for k in (-1,1):
            gradient=str(k*ix.base.d.GRADIENT)
            args=[gradient,'1000'] if onset else ['20000',gradient]
            raw=subprocess.check_output([exe,work,*args])
            full=np.frombuffer(raw,np.float64).reshape(20000,53 if onset else 46)
            x=full[:,:46]
            if onset:
                with np.load(OUT/f'{s}-{arm}-{k}.npz') as z:
                    np.testing.assert_array_equal(x[:1000],z['trace'][:1000])
                if sensor:
                    with np.load(OUT.parent/'dan_i1_onset98'/f'{s}-{arm}-{k}.npz') as z:
                        np.testing.assert_array_equal(full[:1000],z['trace'][:1000])
                np.testing.assert_array_equal(x[:,45],full[:,51:].any(1))
                if k==-1:
                    prefix=full[:1000].copy()
                else:
                    np.testing.assert_array_equal(prefix,full[:1000])
            assert np.isfinite(x).all()
            rows.append(dict(seed=s,arm=arm,sign=k,graph=ix.base.digest(graph),
                             channels=ix.base.digest(work/'brain.orn'),metrics=components(x),heading=classify(x,k)))
            np.savez_compressed(dest/f'{s}-{arm}-{k}.npz',trace=full)
        print(s,arm,flush=True)
    (dest/f'{s}.json').write_text(json.dumps(rows,indent=2))
    return rows


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0' and (DEST/'verified.json').exists()
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--onset',action='store_true')
    parser.add_argument('--sensor',action='store_true')
    args=parser.parse_args()
    onset=args.onset or args.sensor
    dest=OUT.parent/'dan_i1_onset98' if onset else OUT
    if args.sensor:
        dest=OUT.parent/'dan_i1_sensor98'
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True,**({"driver":"odor_onset"} if onset else {}))
        with ProcessPoolExecutor(5 if args.sensor else 6) as pool:
            jobs=[pool.submit(run,exe,root,s,onset,args.sensor) for s in range(6)]
            result=assess([r for job in jobs for r in job.result()])
    (dest/'report.json').write_text(json.dumps(result,indent=2))
    print(result)
