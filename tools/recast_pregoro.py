"""Remove the two measured Pre-goro3 contributions only from the A6 readout."""
from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from recast_forward import DEST,base,read
from local_replay import SOURCE


def main():
    source=json.loads((DEST/'cells.json').read_text())
    pair=['3620633','3946166']
    indices=[source['skids'].index(k) for k in pair]
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    assert all(cells[k]['name'].startswith('Pre-goro3 ') and not cells[k]['fast_sign'] for k in pair)
    edges=[(e['pre'],cells[e['post']]['name'],sum(e['contacts_by_confidence'])) for e in graph['edges']
           if e['pre'] in pair and cells[e['post']]['name'].startswith('gorogoro ')]
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        exe=base.build(Path(tmp),driver='recast_forward')
        for r in source['rows']:
            s,l,g,k=r['tag']
            x=read((s,l,g,-k))
            stop=r['tick']+1001
            with np.load(DEST/f'cells-{s}-{l}-{g}-high.npz') as z:
                c=z['counts']
            np.testing.assert_array_equal(c.sum(1),x[:stop,49])
            data=np.column_stack((x[:stop],x[:stop,49]-c[:,indices].sum(1),x[:stop,50]))
            assert data[:,53].min()>=0
            raw=subprocess.check_output([exe,base.ROOT/f'data/local/research98/seed{s}','0',str(stop)],input=data.tobytes())
            y=np.frombuffer(raw,np.uint8).reshape(stop,4,3)
            np.testing.assert_array_equal(y[:,:2],y[:,2:])
            np.testing.assert_array_equal(y[:,3,1:],x[:stop,43:45])
            counts=y[-1000:,:2].sum(0)
            rows.append(dict(tag=r['tag'],cut=counts[0].tolist(),original=counts[1].tolist()))
    print(edges)
    for name in ('original','cut'):
        print(name,np.sum([r[name] for r in rows],axis=0),[sum(r[name][2] for r in rows if r['tag'][0]==s) for s in range(5)])
    (DEST/'pregoro.json').write_text(json.dumps(dict(edges=edges,rows=rows),indent=2))


if __name__=='__main__':
    main()
