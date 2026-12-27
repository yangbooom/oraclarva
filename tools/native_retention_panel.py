"""Check all matched retention matrices on host, with one shared C++ build."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from check_native_retention import OUT,STAGES,build,check,Path,tempfile,os,json


def run(job):
    root,exe,s,o,g=job
    result=check(root/f'{s}-{o}-{g}',s,o,g,True,executable=exe)
    print(s,o,g,result['exact'],flush=True)
    return result


def summarize(rows):
    keys=set(product(range(6),('AB','BA'),('A+','B+')))
    if len(rows)!=24 or {(r['seed'],r['order'],r['group']) for r in rows}!=keys:
        raise ValueError('missing or duplicate conditions')
    if any(not r['evolved'] or set(r['stages'])!=STAGES for r in rows):
        raise ValueError('expected all evolved stages')
    return {k:sum(bool(r['stages'][k]['exact']) for r in rows) for k in sorted(STAGES)}


if __name__=='__main__':
    if os.getenv('PYTHONHASHSEED')!='0':
        raise RuntimeError('set PYTHONHASHSEED=0')
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=build(root)
        jobs=[(root,exe,*key) for key in product(range(6),('AB','BA'),('A+','B+'))]
        rows=list(pool.map(run,jobs))
    counts=summarize(rows)
    (OUT/'native.json').write_text(json.dumps(dict(exact=counts,rows=rows),indent=2))
    print(counts)
    raise SystemExit(0 if min(counts.values())==24 else 1)
