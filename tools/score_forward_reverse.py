"""Paired gradient reversal with matched position, channel swap and moving controls."""
from matched_odor_cross import DEST,ORDERS,GROUPS,np,A,SOURCE,ix,concentrations,hashlib


def compare(a,b):
    if a.shape!=b.shape or a.shape!=(6,8,40,29) or not np.isfinite([a,b]).all():
        raise ValueError('expected paired cell histories')
    dot=(a*b).sum((2,3)).mean(1)
    all_shifts=(a.sum(2)*b.sum(2)).sum(2).mean(1)
    return np.column_stack((dot,(all_shifts-dot)/39,a.sum((2,3)).mean(1),b.sum((2,3)).mean(1)))


def load():
    panel=np.empty((3,6,2,2,2,3,2,40,29))
    layout=None
    for s,i,j,d in np.ndindex(6,2,2,2):
        k=2*j-1
        o=ORDERS[i]
        width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
        with np.load((A,SOURCE)[d]/f'{s}-{o}-omit-{k}.npz') as z:
            x=z['trace']
        c=concentrations(x,k,width)
        inputs=[c,c[:,::-1],concentrations(x,-k,width)]
        hashes=[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs]
        for g,a in np.ndindex(3,2):
            name=f"{s}-{o}-{k}-{GROUPS[g]}-{'AB'[a]}-{'AB'[d]}.npz"
            with np.load(DEST/name) as z:
                graph=str(z['graph'])
                assert str(z['history'])==hashes[0]
                forward=z['events'][:,3]
            for m,folder in enumerate(('forward_cells','forward_mirror','forward_reverse')):
                with np.load(DEST/folder/name) as z:
                    if layout is None: layout=z['ids']
                    np.testing.assert_array_equal(layout,z['ids'])
                    if m: assert str(z['history'])==hashes[m] and str(z['graph'])==graph
                    cells=z['cells']
                    if m!=1:
                        np.testing.assert_array_equal(cells.sum(1),forward if m==0 else z['events'][:,3])
                    panel[m,s,i,j,d,g,a]=cells.reshape(40,500,29).sum(1)
    return panel,layout


def main():
    panel,ids=load()
    # subtract the omission arm separately in each test odor
    reward=panel[...,:2,:,:,:]-panel[...,2:3,:,:,:]
    diff=reward[...,0,:,:,:]-reward[...,1,:,:,:]
    v=(diff[...,0,:,:]-diff[...,1,:,:])/2
    a=v[0].reshape(6,8,40,29)
    for name,b in [('fixed',v[2]),('swap',v[1]),('moving',v[0,:, :,::-1])]:
        r=compare(a,b.reshape(a.shape))
        ok=(r[:,0]>0)&(r[:,2]*r[:,3]>0)
        print(name,r.round(2),'joint',ok.sum(),'above shift',(r[:,0]>r[:,1]).sum())
    np.savez_compressed(DEST/'forward_contrast.npz',panel=panel,ids=ids)


if __name__=='__main__':
    main()
