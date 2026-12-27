"""Decompose seed 2 +Y divergence by body region and time in saved coordinates."""
from audit_turn_transfer import angle, arc_point, wrap
from t1_single import SOURCE, OUT, np, json


def read(folder):
    with np.load(folder/'2-AB-B+-1.npz') as z:
        x = z['trace']
    assert x.shape==(20000,46) and np.isfinite(x).all()
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    q,h=arc_point(p,.25),arc_point(p,.5)
    angles=np.stack([angle(p[:,0]-q),angle(q-h),angle(h-p[:,-1])],axis=1)
    parts=np.stack([p[:,a:b,1].sum(axis=1)/13 for a,b in ((0,4),(4,7),(7,13))],axis=1)
    np.testing.assert_allclose(parts.sum(1),p[:,:,1].mean(1),atol=1e-10)
    return x,angles,parts


def main():
    a,base,u=read(SOURCE)
    b,single,v=read(OUT)
    delta=wrap(single-base)
    y=v-u
    total=y.sum(1)
    cast=[np.flatnonzero(x[:,45]).tolist() for x in (a,b)]
    assert cast[0][1]==12402 and cast[1][1]==12396
    np.testing.assert_array_equal(a[:11016],b[:11016])
    print(cast)
    for x in (a,b):
        print('A1-A5',[np.flatnonzero(x[:,i]).tolist() for i in range(39,44)])
    times=[11016,12395,12396,12402,12496,12500,12750,12805,12806,13000,13500,14000,15000,15887,15981,17000,18000,19999]
    print('ms, angle delta, center contributions, total')
    for t in times:
        print(t,delta[t].round(4),y[t].round(4),round(total[t],5))
    for data in (delta,y):
        for threshold in (1,10,30):
            print(threshold,[np.flatnonzero(abs(col)>threshold)[:1].tolist() for col in data.T])
    print('precast maxima',np.max(abs(delta[:12396]),axis=0),np.max(abs(y[:12396]),axis=0))
    print('end headings',base[-1],single[-1],'end center',u[-1].sum(),v[-1].sum())
    print('peaks',np.argmax(abs(delta),axis=0),np.max(abs(delta),axis=0))
    np.savez_compressed(OUT/'seed2_y_parts.npz',base_angles=base,single_angles=single,
                        delta_deg=delta,delta_y_um=y,center_y_um=total,cast_ms=json.dumps(cast))


if __name__=='__main__':
    main()
