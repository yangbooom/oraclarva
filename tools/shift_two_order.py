"""Recover all observed anterior firing permutations from the two matched uniform panels."""
from shift_two import DEST,np,json
from collections import Counter


def order(spikes):
    start=spikes[5]
    rows=[]
    for a,b in zip(start,start[1:]):
        seq=sorted((int(t),j) for j in range(1,5) for t in spikes[j] if a<t<b)
        rows.append(dict(a=int(a),b=int(b),order=''.join(str(j) for _,j in seq),
                         offsets=[int(t-a) for t,j in seq]))
    return rows


if __name__=='__main__':
    audit=json.loads((DEST/'verified.json').read_text())
    rows=[]
    for s in range(6):
        with np.load(DEST/f'{s}.npz') as z,np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as ref:
            x=z['trace']
            base={j:ref[f'spikes_A{j}'] for j in range(1,6)}
            new={j:np.flatnonzero(x[:,38+j]) for j in range(1,6)}
        old,changed=order(base),order(new)
        counts=[Counter(r['order'] for r in v) for v in (old,changed)]
        assert counts[1]['4321']==(audit['runs'][s]['all_cycles'] or {}).get('cycles',0)
        print(s,counts)
        rows.append(dict(seed=s,base=old,changed=changed))
    (DEST/'order.json').write_text(json.dumps(rows,indent=2))
