"""Host-only closed-loop loss of odor input after a prespecified time."""
from threshold_motion import (prepare,MOTION,A,SOURCE,ORDERS,ix,np,assess,json,components,
                              os,tempfile,Path,ThreadPoolExecutor,shutil,subprocess)
from choice_transfer import first

DEST=MOTION/'cut8'


def cutoff(x,arm):
    if arm=='fixed':
        return 5000
    if arm!='heading':
        raise ValueError('unknown cut')
    d=x[:,:2]-x[:,9:11]
    t,_=first(np.degrees(np.arctan2(d[:,1],-d[:,0])))
    return t+1 if t>=0 else len(x)


def main(root):
    exe=ix.base.build(root,counter=True,thin=True,odor_cut=True)
    jobs=prepare(root,8)
    def run(item):
        arm,(key,folder,channel,sha,k,_,y)=item
        s,i,b,a,j=key
        with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as z:
            old=z['trace']
        t=cutoff(old,arm)
        path=DEST/arm/('-'.join(map(str,key))+'.npz')
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                d=Path(tmp)
                shutil.copytree(folder,d,dirs_exist_ok=True)
                shutil.copyfile(channel,d/'brain.orn')
                raw=subprocess.check_output([exe,d,'20000',str(k*5000)],env=dict(os.environ,ORACLARVA_CUT_MS=str(t)))
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                np.testing.assert_array_equal(old[:t],x[:t])
                temp=path.with_suffix('.partial.npz')
                np.savez_compressed(temp,trace=x,graph=sha,channels=ix.base.digest(channel),cut=t,gy=k*5000)
                temp.replace(path)
        with np.load(path) as z:
            assert str(z['graph'])==sha and str(z['channels'])==ix.base.digest(channel) and z['gy']==k*5000 and z['cut']==t
            x=z['trace']
            np.testing.assert_array_equal(old[:t],x[:t])
            return key,y,components(x)['center'],t,not np.array_equal(old,x)
    reports={}
    with ThreadPoolExecutor(6) as pool:
        for arm in ('heading','fixed'):
            panel=np.full((6,2,2,2,2,4),np.nan)
            for n,(key,*v) in enumerate(pool.map(run,[(arm,j) for j in jobs]),1):
                panel[key]=v
                if n%24==0: print(arm,n,flush=True)
            r,q=[assess(panel[...,j]) for j in range(2)]
            loss=(np.array(r['seed'])-q['seed']).mean(1)
            reports[arm]=dict(original=r,cut=q,loss=loss.tolist(),positive=int((loss>0).sum()),
                unchanged=int((panel[...,3]==0).sum()),uncut=int((panel[...,2]==20000).sum()))
            print(arm,q['mean'],q['both'],loss,reports[arm]['unchanged'],flush=True)
            (DEST/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
