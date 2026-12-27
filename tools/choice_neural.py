"""Reconstruct bilateral detector events from each closed-loop sensory history."""
from threshold_motion import (prepare,A,SOURCE,ORDERS,ix,np,os,tempfile,Path,
                              ThreadPoolExecutor,shutil,subprocess)
from choice_cut import DEST
from audit_movement_exposure import concentrations

ARMS=('original','heading','fixed')


def read(key,arm):
    s,i,b,a,j=key
    if arm=='original':
        path=(A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{2*j-1}.npz"
    else:
        path=DEST/arm/('-'.join(map(str,key))+'.npz')
    with np.load(path) as z:
        return z['trace'],20000 if arm=='original' else int(z['cut'])


def main(root):
    exe=root/'neural'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_ODOR_CUT',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),'-o',exe],check=True)
    jobs=prepare(root,8)
    ids=ix.learned.cond._S['mbon']
    for folder in set(j[1] for j in jobs):
        (folder/'mbon.txt').write_text(' '.join(map(str,ids)))
    def run(job):
        key,folder,channel,sha,k,_,_=job
        width=float((folder/'body.params').read_text().split()[21])/1000
        path=DEST/'neural'/('-'.join(map(str,key))+'.npz')
        if path.exists():
            return
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d=Path(tmp)
            for name in ('mbon.txt','cast','cast.steer','cast.hold'):
                shutil.copyfile(folder/name,d/name)
            shutil.copyfile(channel,d/'brain.orn')
            rows=[]
            for arm in ARMS:
                x,t=read(key,arm)
                if rows and t==20000:
                    rows.append(rows[0])
                    continue
                c=concentrations(x,k,width)
                raw=subprocess.check_output([exe,d,folder/'brain.olb'],input=c.tobytes(),
                    env=dict(os.environ,ORACLARVA_CUT_MS=str(t)))
                y=np.frombuffer(raw,np.int64).reshape(20000,55)
                np.testing.assert_array_equal(y[:,5:7].any(1),x[:,45])
                if rows:
                    np.testing.assert_array_equal(rows[0][:t],y[:t])
                assert y.min()>=0 and y.max()<256
                rows.append(y.astype(np.uint8))
            tmpfile=path.with_suffix('.partial.npz')
            np.savez_compressed(tmpfile,events=rows,graph=sha)
            tmpfile.replace(path)
    (DEST/'neural').mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        for n,_ in enumerate(pool.map(run,jobs),1):
            if n%12==0: print(n,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
