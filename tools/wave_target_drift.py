"""Fixed-cohort timing of front departure relative to verified shortening troughs."""
from wave_follow import DEST, d, np, json, wrap, angle, arc_point


def analyze(label, folder, window):
    data = json.loads((DEST/f'wave_contraction_follow_{window}.json').read_text())[label]
    paths = {(p['seed'],p['trough'][-1]):p for p in data['panel'] if p['status']=='ok'}
    rows = []
    for row in data['paired']:
        s = row['seed']
        with np.load(folder/f'seed{s}.npz') as z:
            xyz = z['nodes_um'].astype(float)
        front = angle(xyz[:,0]-arc_point(xyz,.25))
        end = [a['ms'] for a in row['samples']]
        path = paths[s,end[0]]
        peak = row['peak']//10
        # Last pose strictly before premotor A5, then measured A5/A1 length minima.
        ix = np.array([(path['path'][0]-1)//10,path['trough'][0]//10,*[t//10 for t in end]])
        assert peak <= ix[0] and (np.diff(ix)>0).all()
        loss = abs(wrap(front-front[peak]))
        np.testing.assert_allclose(loss[ix[2:]],[a['front_loss'] for a in row['samples']])
        peak_ix = peak+int(np.argmax(loss[peak:ix[-1]+1]))
        rows.append(dict(seed=s,start=row['start'],peak=row['peak'],times_ms=(ix*10).tolist(),
                         loss=loss[ix].tolist(),max_ms=peak_ix*10,max_loss=float(loss[peak_ix]),
                         max_pre=float(loss[peak:ix[0]+1].max()),
                         max_first=float(loss[peak:ix[2]+1].max())))
    return rows


if __name__=='__main__':
    report = {}
    for key,folder in [('base',d.STEP.with_suffix('')),('candidate',DEST)]:
        rows = analyze(key,folder,2000)
        assert rows==analyze(key,folder,2500)
        report[key]=rows
        loss=np.array([r['loss'] for r in rows])
        elapsed=np.array([np.array(r['times_ms'])-r['peak'] for r in rows])
        maxima=np.array([r['max_ms'] for r in rows])
        times=np.array([r['times_ms'] for r in rows])
        print(key,len(rows),'elapsed',np.median(elapsed,axis=0))
        print('medians',np.median(loss,axis=0),'paired deltas',np.median(np.diff(loss),axis=0))
        print('first-to-last median',np.median(loss[:,4]-loss[:,2]),'first larger',sum(loss[:,2]>loss[:,4]))
        print('pre larger than last',sum(loss[:,0]>loss[:,4]),'maximum by stage',np.sum(maxima[:,None]<=times,axis=0))
        print('pre to first paired median',np.median(loss[:,2]-loss[:,0]))
        print('first to third by seed', {s:float(np.median([r['loss'][4]-r['loss'][2]
              for r in rows if r['seed']==s])) for s in sorted({r['seed'] for r in rows})})
    (DEST/'wave_target_drift.json').write_text(json.dumps(report,indent=2))
