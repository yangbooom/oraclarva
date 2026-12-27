"""Control for shared random draws when omitting brain mechanosensory spikes."""
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_two_site_touch import ROOT, OUT, build, baseline, BrainContext, make_larva, verify, protocol_fields
from check_native_touch import measure
import numpy as np
import subprocess

DEST = OUT.parent/'touch_sham98'


def run(exe, case):
    folder, seed, stimulus, ref, cord = case
    path = DEST/f'{seed}.npz'
    if path.exists():
        with np.load(path) as z:
            trace = z['trace']
    else:
        raw = subprocess.check_output([exe, folder], input=stimulus)
        trace = np.frombuffer(raw, np.float64).reshape(40000,46)
        np.savez_compressed(path,trace=trace)
    row = measure(trace)
    lines = (ROOT/'data/local/research98/touch98.jsonl').read_text().splitlines()
    [full] = [v for v in map(json.loads,lines) if v['seed']==seed]
    pair = [full['backup_um'],full['resume_um']]
    if [round(v,1) for v in pair] != [ref['displacement_0_5s_um'],ref['displacement_5_15s_um']]:
        raise ValueError('reference mismatch')
    sham = [row['backup_um'],row['resume_um']]
    deleted = [cord['backup_displacement_um'],cord['resume_displacement_um']]
    print(seed,pair,sham,deleted,flush=True)
    return dict(seed=seed,pair=pair,sham=sham,deleted=deleted,**row)


def cases_for_touch():
    p = baseline()['parameters']
    ctx = BrainContext.load(baseline()['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})
    jobs = json.loads((OUT/'manifest.json').read_text())['jobs']
    routes = json.loads((OUT.parent/'touch_routes98.json').read_text())['runs']
    DEST.mkdir(exist_ok=True)
    cases = []
    for seed in (1,5,0,2,3,4):
        folder = ROOT/f'data/local/research98/seed{seed}'
        i,job = next((i,j) for i,(kind,j) in enumerate(jobs) if kind=='touch' and j[:2]==[seed,'head_touch'])
        ref = json.loads((OUT/f'{i}.json').read_text())
        if verify(folder)['seed']!=seed or ref['seed']!=seed or ref['condition']!='head_touch':
            raise ValueError('wrong trial')
        fields = protocol_fields(job,make_larva(dict(p,seed=seed))[0].protocol,ctx)
        [cord] = [r for r in routes if r['seed']==seed and r['condition']=='cord_touch_only']
        cases.append((folder,seed,' '.join(map(str,fields)).encode(),ref,cord))
    return cases


def draw_check(exe,case):
    folder, seed, stimulus, _, _ = case
    raw = subprocess.check_output([exe,folder],input=stimulus)
    changed,output = map(int,raw.split())
    return dict(seed=seed,deleted_background_ms=changed,sham_output_ms=output)


def main(draws=False):
    cases = cases_for_touch()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp),driver='research_touch_draws' if draws else 'research_touch_sham')
        with ThreadPoolExecutor(2 if draws else 3) as pool:
            rows = list(pool.map(lambda case:(draw_check if draws else run)(exe,case),cases))
    (DEST/('draws.json' if draws else 'report.json')).write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    import sys
    main(draws=sys.argv[1:]==["--draws"])
