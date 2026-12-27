"""First detector posterior transfer in the existing B-field hold-cut archive."""
from hashlib import sha256
from matched_hold_cut import SOURCE,DEST,ORDERS,ARMS,ix,np,json,cut
from hold_transfer_cut import angles, measure


def assess(x,y):
    casts=[np.flatnonzero(z[:,45]) for z in (x,y)]
    if not casts[0].size:
        np.testing.assert_array_equal(x,y)
        return dict(status='absent')
    t=int(casts[0][0])
    np.testing.assert_array_equal(x[:t+1],y[:t+1])
    nodes=[z[::10,:39].reshape(-1,13,3)[:,:,:2]*1e6 for z in (x,y)]
    k=t//10
    isol=[any(r['ms']==t for r in measure(p,c)) for p,c in zip(nodes,casts)]
    row=dict(status='detected',ms=t,isolated=isol)
    if k+300>=len(nodes[0]):
        return row
    axes=[angles(p) for p in nodes]
    peak=[]
    for head,_ in axes:
        delta=head[k:k+301]-head[k]
        peak.append(float(delta[np.argmax(abs(delta))]))
    row['peak']=peak
    for dt in (5,10):
        if k+dt*100<len(nodes[0]):
            row[str(dt)]=[float(np.sign(peak[0])*(rear[k+dt*100]-rear[k])) for _,rear in axes]
    return row


def main():
    rows=[]
    for s in range(6):
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        hold=(ix.base.ROOT/f'data/local/research98/seed{s}/cast.hold').read_text()
        digest=sha256(cut(hold).encode()).hexdigest()
        for o in ORDERS:
            for a in ARMS:
                for k in (-1,1):
                    ref,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,a,k)]
                    name=f'{s}-{o}-{a}-{k}.npz'
                    with np.load(SOURCE/name) as orig,np.load(DEST/name) as ablated:
                        assert ablated['hold'].item()==digest and ablated['graph'].item()==ref['graph']
                        assert ablated['channels'].item()==ref['channels'] and ablated['gy'].item()==5000*k
                        rows.append(dict(seed=s,order=o,arm=a,sign=k,**assess(orig['trace'],ablated['trace'])))
    print('absent',sum(r['status']=='absent' for r in rows))
    for mode in ('isolated','all'):
        for dt in ('5','10'):
            v=[r for r in rows if dt in r and (mode=='all' or all(r['isolated']))]
            print(mode,dt,len(v))
            if not v:
                continue
            x=np.array([r[dt] for r in v])
            p=np.array([r['peak'] for r in v])
            print('head',np.median(abs(p),axis=0), 'same',sum(p.prod(1)>0),'rear',np.median(x,axis=0),'30+', (x>=30).sum(0))
            for s in range(6):
                a=x[[r['seed']==s for r in v]]
                print(s,len(a),round(np.median(a[:,0]-a[:,1]),4) if len(a) else None)
    (DEST/'rotation.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
