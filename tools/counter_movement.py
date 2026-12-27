"""Frozen second-slot learning, indexed stimulus draws during retrieval only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import order_movement as order

THIN = os.environ.get('ORACLARVA_THIN') == '1'
DEST = order.DEST.parent/('thin_movement98' if THIN else 'counter_movement98')


def scores(path):
    rows = {}
    for seed in range(6):
        data = json.loads((path/f'{seed}.json').read_text())
        entries = {(r['group'],r['odor'],r['sign']): r['y_um'] for r in data['rows']}
        if len(data['rows']) != 8 or data['seed'] != seed or order.memory_score(entries)!=data['score']:
            raise ValueError('invalid paired readout')
        rows[seed] = data['score']
    return rows


def report():
    old, new = scores(order.DEST), scores(DEST)
    return order.summarize({s:dict(**new[s],delta=new[s]['reciprocal_um']-old[s]['reciprocal_um'])
                            for s in range(6)},'paired')


def worker(exe, seed):
    ref, _, labels = order.load_reference()
    order.setup(ref['fit'],ref['parameters'])
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        order.run(exe,Path(tmp),seed,ref['parameters'],labels,DEST)


if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('Set PYTHONHASHSEED=0')
    if len(sys.argv)==3:
        worker(sys.argv[1],int(sys.argv[2]))
    else:
        DEST.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            exe = order.build(Path(tmp),counter=True,thin=THIN)
            def start(seed):
                if not (DEST/f'{seed}.json').exists():
                    subprocess.run([sys.executable,__file__,exe,str(seed)],check=True)
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(start,range(6)))
        print(json.dumps(report(),indent=2))
