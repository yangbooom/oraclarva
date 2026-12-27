"""Static checks by default. --run crosses only the cast detector noise seed."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from audit_first_heading import ROOT
from export_research_bundle import ROOT as REPO,verify,digest


def prepare(x):
    if (x.shape!=(20000,7) or not np.isfinite(x).all() or (x<0).any()
            or (x!=np.floor(x)).any() or (x[:,5:]>1).any() or (x>65536).any()):
        raise ValueError('invalid delivered channels')
    hits=np.flatnonzero(x[:,5:].any(1))
    t=int(hits[0]) if hits.size else None
    n=20000 if t is None else t+1
    expected=(t,0 if t is None else int(x[t,5]+2*x[t,6]))
    return np.ascontiguousarray(x[:n,[0,1,4]],dtype=np.int64),expected


def parse(raw,n):
    tick,side=map(int,raw.split())
    if (tick,side)==(-1,0):
        return None,0
    if not (0<=tick<n and 1<=side<=3):
        raise ValueError('invalid event')
    return tick,side


def fixtures():
    files=[]
    states=set()
    for seed in range(6):
        folder=REPO/f'data/local/research98/seed{seed}'
        if verify(folder)['seed']!=seed:
            raise ValueError('wrong bundle')
        path=folder/'cast'
        lines=path.read_text().splitlines()
        states.add(tuple(lines[1:3]))
        static=(lines[0],lines[3:],path.with_suffix('.steer').read_bytes(),
                path.with_suffix('.hold').read_bytes())
        if files and static!=ref:
            raise ValueError('non-noise parameters changed')
        ref=static
        files.append(path)
    if len(states)!=6:
        raise ValueError('duplicated noise fixture')
    return files


def inputs():
    for slot in (1,2):
        for group in ('A+','B+'):
            tag=f'5-{slot}-{group}'
            graph=digest(ROOT/f'cross_square98/{tag}.olb')
            with np.load(ROOT/f'uniform_order98/5_{slot}_{group}.npz') as z:
                assert str(z['graph'])==graph
                blank=z['trace']
            with np.load(ROOT/f'hjk_replay98/{tag}-0.npz') as z:
                assert z['names'].tolist()==['left','right','mdn','forward','pdm','cast_left','cast_right']
                baseline=z['original']
            assert not baseline[:,5:].any() and not blank[:,45].any()
            yield tag,0,*prepare(baseline)
            for k in (-1,1):
                with np.load(ROOT/f'hjk_replay98/{tag}-{k}.npz') as z:
                    np.testing.assert_array_equal(z['original'],baseline)
                with np.load(ROOT/f'odor_onset98/{tag}-{k}.npz') as z:
                    assert str(z['graph'])==graph and int(z['onset'])==1000
                    x=z['trace']
                np.testing.assert_array_equal(x[:1000,:46],blank[:1000])
                np.testing.assert_array_equal(x[:1000,46:],baseline[:1000])
                np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
                yield tag,k,*prepare(x[:,46:])


def run(exe,files,jobs):
    rows=[]
    for tag,sign,a,expected in jobs:
        events=[]
        for seed,path in enumerate(files):
            raw=subprocess.check_output([exe,path,str(len(a))],input=a.tobytes())
            tick,side=parse(raw,len(a))
            if seed==5 and (tick,side)!=expected:
                raise ValueError(f'original mismatch {tag} {sign}')
            events.append(dict(noise=seed,tick=tick,side=side))
        rows.append(dict(tag=tag,sign=sign,observed_ms=len(a),events=events))
    for r in rows:
        if r['sign']==0:
            continue
        control,=[z for z in rows if z['tag']==r['tag'] and z['sign']==0]
        n=r['observed_ms']
        r['matched_uniform']=[e['tick'] if e['tick'] is not None and e['tick']<n else None
                              for e in control['events']]
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='perform serial detector replays')
    args=parser.parse_args()
    if not __debug__:
        raise ValueError('checks require assertions')
    files=fixtures()
    jobs=list(inputs())
    native=REPO/'native'
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'noise'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        native/'seed5_noise.cpp',native/'mobile_cast.cpp',native/'lif_core.cpp','-o',exe],check=True)
        print('verified fixtures and histories, driver built',len(files),len(jobs))
        if not args.run:
            return
        rows=run(exe,files,jobs)
    for r in rows:
        print(r['tag'],r['sign'],r['observed_ms'],[e['tick'] for e in r['events']])
    (ROOT/'seed5_noise98.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
