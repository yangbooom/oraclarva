"""Uniform assay cutting A1 recovery, descending dVNC drive, or both at A6."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import subprocess
import shutil
import json
import numpy as np
from pdm_routes import ROOT,DEST,build,verify
from score_pdm_routes import measure
from score_pregoro import trains
from hjk_mirror_prefix import first

OUT=DEST/'recovery_lesion'


def remove_edge(text):
    edge='synapse 10 18 1.8e-09 excitatory 600'
    lines=text.splitlines(keepends=True)
    if sum(line.strip()==edge for line in lines)!=1:
        raise ValueError('wrong recovery edge count')
    return ''.join(line for line in lines if line.strip()!=edge)


def output_dir(descending):
    if descending=="both":
        return DEST/"double_lesion"
    return DEST/"descending_lesion" if descending else OUT


def run(exe,root,s,descending=False):
    out=output_dir(descending)
    source=ROOT/f'data/local/research98/seed{s}'
    spec=verify(source)
    assert spec['seed']==s
    folder=root/str(s)
    folder.mkdir()
    for name in spec['files']:
        shutil.copyfile(source/name,folder/name)
    axial=folder/'axial'
    if not descending or descending=="both":
        axial.write_text(remove_edge(axial.read_text()))
    raw=subprocess.check_output([exe,folder,'1','1'])
    data=np.frombuffer(raw,np.float64).reshape(40000,55)
    x=data[:,:54]
    with np.load(DEST/f'{s}_11.npz') as z:
        ref=z['x']
    np.testing.assert_array_equal(x[:,45:],ref[:,45:])
    events=np.flatnonzero(data[:,54])
    n=min(40000,int(events[0])+600) if events.size else 40000
    if descending:
        incoming=np.flatnonzero(ref[:,49])
        n=int(incoming[0]) if incoming.size else 40000
    np.testing.assert_array_equal(x[:n],ref[:n])
    assert np.isfinite(data).all()
    row=dict(seed=s,first_arrival=n,position=first((ref[:,:39]!=x[:,:39]).any(1)),
             a6_change=first(ref[:,44]!=x[:,44]),recovery=events.tolist())
    for key,y in [('original',ref),('cut',x)]:
        row[key]=dict(**measure(y),complete=len(trains(y)),a6=int(y[:,44].sum()),
                      a5_ticks=np.flatnonzero(y[:,43]).tolist())
    np.savez_compressed(out/f'{s}.npz',trace=data)
    print(s,n,row['a6_change'],row['original']['complete'],row['cut']['complete'],flush=True)
    return row


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--descending',action='store_true')
    parser.add_argument('--both',action='store_const',dest='descending',const='both')
    descending=parser.parse_args().descending
    out=output_dir(descending)
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        host=ROOT/'native/research_pdm_routes.cpp'
        local=root/'native'
        local.mkdir()
        for pattern in ('*.cpp','*.hpp','*.h','*.inc'):
            for f in host.parent.glob(pattern):
                shutil.copyfile(f,local/f.name)
        if descending:
            header=local/'research_loop.hpp'
            code=header.read_text()
            token='StepWithFeedback({counts[2], counts[3], sez_input}'
            assert code.count(token)==1
            header.write_text(code.replace(token,'StepWithFeedback({counts[2], 0, sez_input}'))
        marker='    const double sez=loop.touch_spikes[43];'
        src=host.read_text()
        assert src.count(marker)==1
        src=src.replace(marker,marker+'\n    const double recovery=loop.touch_spikes[10];')
        (local/host.name).write_text(src.replace('sizeof(double));\n  }','sizeof(double));\n    std::cout.write(reinterpret_cast<const char*>(&recovery),sizeof(double));\n  }'))
        import check_native_research as native
        previous=native.ROOT
        try:
            native.ROOT=root
            exe=build(root,driver='research_pdm_routes')
        finally:
            native.ROOT=previous
        with ThreadPoolExecutor(6) as pool:
            rows=list(pool.map(lambda s:run(exe,root,s,descending),range(6)))
    (out/'report.json').write_text(json.dumps(rows,indent=2))
