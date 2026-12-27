"""Matched gradient reversal and no-odor motor controls through first divergence."""
from gradient_prefix import (CACHE,DEST,OUT,ix,np,ThreadPoolExecutor,subprocess,Path,
                             tempfile,identify,Counter,json,first)


def main(root):
    exe=ix.base.build(root,driver='motor_prefix')
    mirror=root/'mirror'
    exe.rename(mirror)
    blank=ix.base.build(root,driver='gradient_blank')
    with np.load(DEST/'dynamic.npz') as z:
        index={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    def run(key):
        m,s,i,b,a=key
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        pair=np.empty((20000,2,53))
        times=[]
        for j in range(2):
            with np.load(OUT/f'{m}-{s}-{i}-{b}-{a}-{j}.npz') as z:
                pair[:,j,:46]=z['trace']
                graph,channel=z['graph'],z['channels']
                assert z['gy']==5000*(2*j-1)
            def read(h):
                with np.load(CACHE/(index[s,i,1+2*m+b,a,h]+'.npz')) as z:
                    assert z['graph']==graph and z['channels']==channel
                    return z['events'][:,:7]
            pair[:,j,46:]=read(j+5)
            bg=read(4)
            sent=np.column_stack((pair[:,j],bg))
            t=int(subprocess.check_output([blank,base],input=sent.tobytes()))
            assert first((sent[:,46:51]!=bg[:,:5]).any(1))<=t
            times.append(t)
        xyz=first((pair[:,0,:39]!=pair[:,1,:39]).any(1))
        row=dict(key=key,xyz=xyz,blank=times,driver='none')
        if xyz<20000:
            diff=(pair[:xyz+1,0,46:51]!=pair[:xyz+1,1,46:51]).any(0)
            mask=int(diff[:2].any())+2*int(diff[2])+4*int(diff[3])+24*int(diff[4])
            raw=subprocess.check_output([mirror,base,str(mask)],input=pair[:xyz+1].tobytes())
            v=list(map(int,raw.split()))
            assert v[4]==xyz and 0<=v[0]<=xyz and min(times)<=v[0]
            row.update(driver=identify(v[5:]),control=v[0],masks=v[5:])
        return row
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(run,np.ndindex(2,6,2,2,2)))
    (OUT/'mirror_prefix.json').write_text(json.dumps(rows,indent=2))
    table={tuple(r['key']):r['blank'] for r in rows}
    result=Counter()
    for r in json.loads((OUT/'prefix.json').read_text()):
        if r['driver']=='none': continue
        m,s,i,a,j=r['key']
        t=min(table[m,s,i,b,a][j] for b in (0,1))
        u=r['times'][0]
        result[r['driver'],'before' if u<t else 'same' if u==t else 'after']+=1
    print('mirror',Counter(r['driver'] for r in rows),'blank',result)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
