"""Cross observed receptor histories and frozen brains without moving a body."""
from matched_replay import (DEST,ix,np,json,graph_for,prepare,subprocess,
                            tempfile,Path,ThreadPoolExecutor)
OUT = DEST.parent/'cross_seed98'


def replay(exe,folder,s,d):
    with np.load(DEST/f'{d}-AB-B+-1.npz') as z:
        c = z['concentration']
        ref = z['events']
    if c.shape!=(20000,2) or not np.isfinite(c).all():
        raise ValueError('bad input')
    graphs = [graph_for(s,'AB',a) for a in ('B+','omit')]
    with np.load(DEST/f'{s}-AB-B+-1.npz') as z:
        np.testing.assert_array_equal(z['graphs'],[ix.base.digest(g) for g in graphs])
    raw = subprocess.check_output([exe,folder,*graphs],input=c.tobytes())
    x = np.frombuffer(raw,np.int64).reshape(20000,2,9)
    if s==d:
        np.testing.assert_array_equal(x,ref)
    np.savez_compressed(OUT/f'{s}-{d}.npz',events=x,concentration=c)
    print(s,d,x[:,0,5:7].sum(),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','hjk_sensory_replay')),
                        '-o',exe],check=True)
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                st=ix.learned.cond._S
                with (folder/'mbon.txt').open('w') as f:
                    for group in ('app_local','av_local'):
                        ids=st['mbon'][st[group]]
                        print(len(ids),*ids,file=f)
                for d in range(6):
                    jobs.append(pool.submit(replay,exe,folder,s,d))
            for job in jobs:
                job.result()


if __name__=='__main__':
    main()
