"""Opposite post-trigger sensory ramps on a common frozen graph."""
from mbe_replay import (OUT,ORDERS,ix,paths,bundle,np,json,os,Path,tempfile,
                        ThreadPoolExecutor,subprocess,shutil)
ROOT=OUT/'panel'


def stimulus(t):
    return np.clip((np.arange(t+5001)-t)/1000.,0,1)*.1


def run(exe,folder,s,o,e,odor,i):
    tag=f'{s}-{o}-{e}'
    with np.load(ROOT/f'{tag}-blank-0-0.npz') as z:
        blank=z['events'][:,i]
    ticks=np.flatnonzero(blank[:,5:7].any(1))
    if not ticks.size or ticks[0]+5000>=20000:
        return None
    t=int(ticks[0])
    g=paths(s,o,e)[2*i]
    c=stimulus(t)
    raw=subprocess.check_output([exe,folder,g,g,str(len(c))],input=c.tobytes())
    x=np.frombuffer(raw,np.int64).reshape(len(c),2,9)
    delays=[]
    for j in range(2):
        np.testing.assert_array_equal(x[:t+1,j],blank[:t+1])
        y=np.flatnonzero(x[t+1:,j,5:7].any(1))
        delays.append(int(y[0])+1 if len(y) else 5000)
    np.savez_compressed(ROOT/'ramps'/f'{tag}-{odor}-{i}.npz',events=x,trigger=t,delays=delays)
    return delays[0]-delays[1]


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    (ROOT/'ramps').mkdir(exist_ok=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=root/'ramp'
        src=(native/'hjk_sensory_replay.cpp').read_text()
        src=src.replace('argc != 4','argc != 5').replace('t<20000','t<std::stoi(argv[4])')
        src=src[:src.index('    double c[2]')]+'''    double dc;
    if (!std::cin.read(reinterpret_cast<char*>(&dc),sizeof(dc))) return 5;
    double v=.5+dc;
'''+src[src.index('    auto step='):]
        src=src.replace('c[0],c[1]','v,v').replace('step(restored,b);','v=.5-dc; step(restored,b);')
        src=src.replace('if (original.sensory()!=restored.sensory()) return 7;',
                        'if (!dc && original.sensory()!=restored.sensory()) return 7;')
        (root/'ramp.cpp').write_text(src)
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN','-I',native,*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast')),
                        root/'ramp.cpp','-o',exe],check=True)
        jobs={}
        for s in range(6):
            original=bundle(root,ctx,labels,ref,s)
            for odor in 'AB':
                folder=root/f'{s}{odor}'
                shutil.copytree(original,folder)
                shutil.copyfile(folder/f'{odor}.orn',folder/'brain.orn')
                for o in ORDERS:
                    for e in (0,1):
                        for i in (0,1):
                            jobs[s,o,e,i,odor]=pool.submit(run,exe,folder,s,o,e,odor,i)
        result={}
        for s in range(6):
            rows=[[jobs[s,o,e,i,odor].result() for i in (0,1) for odor in 'AB']
                  for o in ORDERS for e in (0,1)]
            result[s]=rows
            valid=[r for r in rows if None not in r]
            print(s,rows,np.mean(valid,0) if valid else None,flush=True)
        (ROOT/'ramps/report.json').write_text(json.dumps(result,indent=2))
