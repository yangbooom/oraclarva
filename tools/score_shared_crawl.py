"""Check six uniform pilot records and compare to the original Step 98 panel."""
from shared_crawl import DEST,d,json,np


def summarize(rows):
    if len(rows)!=6 or {r['seed'] for r in rows}!=set(range(6)):
        raise ValueError('expected six distinct pilot seeds')
    a=[r['all_cycles'] for r in rows]
    if not all(a):
        raise ValueError('no valid cycle for one or more seeds')
    stride=np.array([v['stride_um'] for v in a])
    period=np.array([v['period_s'] for v in a])
    c=np.array([[v['contraction_percent'][key] for key in d.crawl.SEGS] for v in a])
    if not all(np.isfinite(z).all() for z in (stride,period,c)):
        raise ValueError('nonfinite measurements')
    return dict(stride=stride.tolist(),median=float(np.median(stride)),
                stride_ok=int(((stride>=140)&(stride<=179)).sum()),
                period=[float(period.min()),float(period.max())],
                period_ok=int(((period>=3.75)&(period<=6.12)).sum()),
                contraction=[float(c.min()),float(c.max())],
                pilot_ok=int(((c>=41)&(c<=54)).all(1).sum()),
                final_range_ok=int(((c>=39)&(c<=54)).all(1).sum()),
                cycles=[v['cycles'] for v in a],
                speed=float(np.median([r['full_motion']['signed_speed_um_s'] for r in rows])))


def main():
    base=sorted(json.loads(d.STEP.read_text())['runs'],key=lambda r:r['seed'])
    probe=[]
    lows=[]
    for s in range(6):
        r=json.loads((DEST/f'{s}.json').read_text())
        path=DEST/f'seed{s}.npz'
        assert r['run']['seed']==s and d.digest(path)==r['trace']
        assert d.check_trace(r['run'],path)==r['speed_residual']
        d.check_trace(base[s])
        probe.append(r['run'])
        lows.append(r['low'])
    out=dict(original=summarize(base),candidate=summarize(probe),minimum_v=lows)
    print(out)
    (DEST/'verified.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
