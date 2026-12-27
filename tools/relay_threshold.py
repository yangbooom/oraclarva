"""Evaluate local A5 crossing on the same recorded inputs up to the first spike."""
from relay_phase import DEST,np,inputs,reconstruct,json


def integrate(current,v0,method):
    v=float(v0)
    values=[]
    for row in current:
        q=-float(sum(row[1:]))/10 if method!='current' else 0.
        i=float(sum(row))
        if method=='exact':
            rate=.05+5*q
            v+=(-rate*v+5*i)*(-np.expm1(-rate))/rate
        elif method in ('current','semi'):
            v=(.95*v+5*i)/(1+5*q)
        else:
            raise ValueError(method)
        values.append(float(v))
        if v>=15:
            break
    return values


def main():
    results={}
    for name in ('current','conductance'):
        with np.load(DEST/f'phase-{name}.npz') as z:
            y=z['events']
        v=reconstruct(y,name=='conductance')
        np.testing.assert_array_equal(v>=15,y[:,17])
        inp=inputs(y[:,[18,9,17,43,25,23,10]])
        t,=np.flatnonzero(y[25500:26500,9])+25500+570
        assert not y[t-103:t,17].any()
        results[name]={}
        for method in ('current','semi','exact'):
            vals=integrate(inp[t-100:t+100],v[t-101],method)
            if method==('current' if name=='current' else 'semi'):
                np.testing.assert_allclose(vals,v[t-100:t-100+len(vals)],rtol=0,atol=1e-10)
            event=int(t-101+len(vals)) if vals[-1]>=15 else None
            results[name][method]=dict(peak=max(vals[100:]),tick=event)
    print(results)
    (DEST/'threshold.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
