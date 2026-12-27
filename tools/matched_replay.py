"""Cross frozen B+ and sugar-omission graphs on both observed B paths."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, subprocess, tempfile
from verify_matched_movement import DEST as SOURCE,graph_for,ORDERS,ix,np,json
from replay_hjk_sensory import prepare,concentrations

DEST=SOURCE.parent/'matched_replay98'
GROUPS=('B+','omit')


def run(exe,folder,s,o,source,k,sizes,*,swap=False):
    graphs=[graph_for(s,o,a) for a in GROUPS]
    rows=json.loads((SOURCE/f'{s}.json').read_text())
    for a,g in zip(GROUPS,graphs):
        m,=[r for r in rows if (r['order'],r['arm'],r['sign'])==(o,a,k or 1)]
        assert m['seed']==s and m['channels']==ix.base.digest(folder/'brain.orn')
        assert m['graph']==ix.base.digest(g)
    if k:
        with np.load(SOURCE/f'{s}-{o}-{source}-{k}.npz') as z:
            trace=z['trace']
        width=float((folder/'body.params').read_text().split()[21])/1000
        c=concentrations(trace,k,width)
    else:
        c=np.full((20000,2),.5)
    if swap:
        c=c[:, ::-1].copy()
    raw=subprocess.check_output([exe,folder,*graphs],input=c.tobytes())
    x=np.frombuffer(raw,np.int64).reshape(20000,2,9)
    assert x.min()>=0 and x[:,:,5:7].max()<=1
    if k and not swap:
        np.testing.assert_array_equal(x[:,GROUPS.index(source),5:7].any(1),trace[:,45])
    name=f'{s}-{o}-{source}-{k}'
    dest=SWAP if swap else DEST
    np.savez_compressed(dest/f'{name}.npz',events=x,concentration=c,sizes=sizes,
                        graphs=[ix.base.digest(g) for g in graphs])
    print(name,flush=True)


SWAP=DEST.parent/'matched_swap98'


def main(*,swap=False):
    if swap:
        SWAP.mkdir(exist_ok=True)
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','hjk_sensory_replay')),
                        '-o',exe],check=True)
        with ThreadPoolExecutor(3) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                st=ix.learned.cond._S
                sizes=[]
                with (folder/'mbon.txt').open('w') as f:
                    for group in ('app_local','av_local'):
                        ids=st['mbon'][st[group]]
                        print(len(ids),*ids,file=f)
                        sizes.append(len(ids))
                for o in ORDERS:
                    for a,k in [('blank',0)]+[(g,k) for g in GROUPS for k in (-1,1)]:
                        if swap and not k:
                            continue
                        jobs.append(pool.submit(run,exe,folder,s,o,a,k,sizes,swap=swap))
            for job in jobs:
                job.result()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swap",action="store_true")
    main(swap=parser.parse_args().swap)
