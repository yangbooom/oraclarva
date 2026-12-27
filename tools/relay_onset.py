"""Trace first accepted sensory input, ORN and descending divergence on matched graphs."""
from relay_feedback import (np,ix,DEST,MOVEMENT,prepare,concentrations,Path,os,subprocess,
                            tempfile,json,ThreadPoolExecutor)
from uniform_order import first


def compile_probe(root, driver="relay_onset.cpp"):
    src=ix.base.ROOT/'native'
    text=(src/'mobile_brain.cpp').read_text()
    for old,new in [('g_[item.neuron] += 68.75;', '{ observe(0,tick_,item.neuron); g_[item.neuron] += 68.75; }'),
                    ('g_[i] += bg_weight_;','{ observe(1,tick_,i); g_[i] += bg_weight_; }'),
                    ('fired_.push_back(i);','observe(2,tick_,i); fired_.push_back(i);')]:
        assert old in text
        text=text.replace(old,new)
    probe=root/'probe.cpp'
    probe.write_text('void observe(int,long long,int);\n'+text)
    exe=root/'onset'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-I',src,probe,src/'mobile_plasticity.cpp',src/driver,'-o',exe],check=True)
    return exe


def run(exe,folder,s,job):
    root,l,g,n,t,target=job
    k=t['sign']
    tag=f'{s}-{l}-{g}-{k}'
    width=float((folder/'body.params').read_text().split()[21])/1000
    with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
        a=z['trace']
    with np.load(MOVEMENT/f'{tag}.npz') as z:
        b=z['trace']
    ca,cb=[concentrations(y,k,width) for y in (a,b)]
    with np.load(DEST/f'{tag}.npz') as z:
        x,y=z['original_path'],z['cut_path']
    delta=abs(ca-cb).max(1)
    time=first(delta>0)
    row=dict(seed=s,tag=tag,pose=first((a[:,:39]!=b[:,:39]).any(1)),concentration=time,
             max_delta=float(delta.max()),micron=first(delta>=.005))
    if time is None:
        np.testing.assert_array_equal(x,y)
        return row
    assert time>row['pose']
    for i,graph in enumerate([ix.GRAPHS/f'{s}-{l}-{g}.olb',target]):
        data=np.column_stack([ca,cb])
        raw=subprocess.check_output([exe,graph,folder/'brain.orn',folder/'ids'],input=data.tobytes())
        pos,bg,spike,orn,dn,fwd,pdm,sens=map(int,raw.split())
        expected=first((x[:,i,:5]!=y[:,i,:5]).any(1))
        assert dn==(-1 if expected is None else expected)
        arrival=min((v for v in (pos,bg) if v>=0),default=-1)
        assert sens==time and (arrival<0 or arrival>=time*10)
        assert spike<0 or 0<=arrival<=spike
        assert dn<0 or 0<=spike<dn*10
        row[str(i)]=dict(positive=pos,background=bg,spike=spike,orn=orn,downstream=dn,
                         delta=None if arrival<0 else float(delta[arrival//10]))
    return row


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=compile_probe(root)
        with ThreadPoolExecutor(5) as pool:
            tasks=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                jobs=list(prepare(folder,s,cut_forward=True))
                (folder/'ids').write_text(' '.join(map(str,ix.learned.cond._S['odor_b'])))
                tasks.extend(pool.submit(run,exe,folder,s,j) for j in jobs)
            rows=[t.result() for t in tasks]
    (DEST/'onset.json').write_text(json.dumps(rows,indent=2))
