"""Separate the two forward gates while preserving backward recovery in the shared model."""
from shared_pair_clock import (DEST as FULL,clock,transform,host,cases_for_touch,DT,Path,
    ThreadPoolExecutor,shutil,subprocess,np,tempfile)
from score_shared_pair_touch import score,json

DEST=FULL.parent/'pair_touch_factorial98'


def build(root,driver='research_reignition'):
    native=root/'native'
    native.mkdir()
    for ext in ('cpp','hpp','h','inc'):
        for p in (host.ROOT/'native').glob('*.'+ext):
            shutil.copyfile(p,native/p.name)
    p=native/'mobile_feedback.hpp'
    text=p.read_text()
    token='const double forward = std::max(0., 1. - pair_gate);'
    assert text.count(token)==1
    p.write_text(text.replace(token,'const double forward = 1.;'))
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver=driver)
    finally:
        host.ROOT=prev


def run(exe,root,case,mode):
    source,s,stimulus,_,_=case
    folder=root/f'{s}-{mode}'
    shutil.copytree(source,folder)
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    b=clock(bridge.read_text(),path.read_text())
    bridge.write_text(b if mode[0]=='1' else b.replace('25 2.0 4e-09','25 2.0 0'))
    path.write_text(transform(path.read_text(),True))
    raw=subprocess.check_output([exe,folder],input=stimulus)
    a=np.frombuffer(raw,DT).reshape(40000)
    x,y=a['trace'],a['events']
    assert not y[:,3].any()
    with np.load(FULL/f'{s}-shared.npz') as z:
        hits=np.flatnonzero(z['events'][:,25])
        end=int(hits[0])+1 if hits.size else 40000
        np.testing.assert_array_equal(x[:end],z['trace'][:end])
        np.testing.assert_array_equal(y[:end],z['events'][:end])
    np.savez_compressed(DEST/f'{s}-{mode}.npz',trace=x,events=y)
    print(s,mode,flush=True)


def report():
    data={}
    for mode in ('11','01','10','00'):
        rows=[]
        for s in range(6):
            path=FULL/f'{s}-shared.npz' if mode=='11' else DEST/f'{s}-{mode}.npz'
            with np.load(path) as z:
                rows.append(score(z['trace'],z['events']))
        print(mode,[(key,sum(r[key] for r in rows)) for key in ('retreat','success','recovery','mdn')])
        data[mode]=rows
    (DEST/'report.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    cases=cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        on=root/'on'
        off=root/'off'
        on.mkdir()
        off.mkdir()
        normal=host.build(on,driver='research_reignition')
        ungated=build(off)
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(run,normal if m[1]=='1' else ungated,root,c,m)
                  for m in ('01','10','00') for c in cases]
            for job in jobs:
                job.result()
    report()
