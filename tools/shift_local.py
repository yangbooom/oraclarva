"""Seed 0 local contractions from archived 10 ms lengths, no integration."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
for shift in (1, 2):
    with np.load(root/('crawl_v98/seed0.npz' if shift == 1 else 'shift_two98/0.npz')) as z:
        if shift == 2:
            x = z['trace']
            lengths = np.linalg.norm(np.diff(x[::10,:39].reshape(-1,13,3),axis=1),axis=2)*1e6
        else:
            lengths = z['lengths_um']
        for j in (2,1):
            events = z[f'spikes_A{j}'] if shift == 1 else np.flatnonzero(x[:,38+j])
            length = lengths[:,3+j]
            for lo, hi in ((0,31732),(31732,120000)):
                selected = events[(lo<=events)&(events<hi)]
                samples = []
                for a,b in zip(selected,selected[1:]):
                    start = (a+9)//10
                    window = length[start:(b+9)//10]
                    samples.append([(window.max()-window.min())*100/window.max(),
                                    (start+window.argmin())*10, b-a])
                amp, trough, period = np.array(samples).T
                print(shift,j,lo,len(amp),np.median(amp),np.median(np.diff(trough)),np.median(period),trough.astype(int))
        import json
        rows = json.loads((root/'shift_two98/order.json').read_text())[0]['base' if shift==1 else 'changed']
        for before in (True,False):
            lags=[]
            for row in rows:
                if (row['a']<31732)!=before or len(row['order'])!=4:
                    continue
                times=[]
                for j in (2,1):
                    i = (row['a']+row['offsets'][row['order'].index(str(j))]+9)//10
                    times.append((i+lengths[i:i+200,3+j].argmin())*10)
                lags.append(times[1]-times[0])
            print('lag',shift,before,len(lags),np.median(lags),min(lags),max(lags))
