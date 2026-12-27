"""Compare first descending differences with pre-step concentration changes."""
from audit_movement_exposure import ROOT,DEST,concentrations,np,json
from hashlib import sha256
from collections import Counter


def first(b):
    idx=np.flatnonzero(b)
    return int(idx[0]) if len(idx) else 20000


root=DEST.parent/'matched_odor_cross98'
rows=json.loads((root/'forward_odor.json').read_text())
assert len(rows)==48
for r in rows:
    s,o,k,d,g=[r[key] for key in ('seed','order','k','odor','arm')]
    width=float((ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
    folder=DEST.parent/('matched_a98' if d=='A' else 'matched_movement98')
    with np.load(folder/f'{s}-{o}-omit-{k}.npz') as z:
        x=z['trace']
    c=concentrations(x,k,width)
    change=abs(c-c[0]).max(1)
    v=[]
    for arm in ('omit',g):
        with np.load(root/f'{s}-{o}-{k}-{arm}-{d}-{d}.npz') as z:
            assert sha256(c.tobytes()).hexdigest()==z['history'].item()
            v.append(z['events'][:,3])
    f=first(v[0]!=v[1])
    assert f==r['first']
    r.update(exact=first(change>0),numerical=first(change>1e-12),one_um=first(change>=.005),
             cast=first(x[:,45]),peak=change[:f+1].max(),initial=c[0],control=r['times'][0])
for s in (*range(6),'all'):
    sub=[r for r in rows if s in (r['seed'],'all')]
    if not sub:continue
    print(s,len(sub),'first range',min(r['first'] for r in sub),max(r['first'] for r in sub))
    for key in ('exact','numerical','one_um','cast','control'):
        v=np.array([r['first']-r[key] for r in sub])
        print(key,(v<0).sum(),(v==0).sum(),(v>0).sum(),np.percentile(v,[0,50,100]),'abs',sorted(set(r[key] for r in sub))[:8])
print('pre',Counter((r['seed'],r['result'],r['arm']) for r in rows if r['first']<r['numerical']))
print('init',rows[0]['initial'])
print('pre peak',max(r['peak'] for r in rows if r['first']<r['numerical']))
print('post lags',np.percentile([r['first']-r['one_um'] for r in rows if r['first']>r['one_um']],[0,50,100]))
print('control before',Counter(r['seed'] for r in rows if r['control']<r['one_um']))
print('early details',[(r['seed'],r['order'],r['odor'],r['arm'],r['k'],r['first'],r['control']) for r in rows if r['first']<r['numerical']])
