"""Replay T1 descending events with paired local detector streams."""
from t1_feedback import OUT,SOURCE,ix,subprocess,np,tempfile,Path,first,json


def pack(dn):
    if dn.shape!=(20000,2,5) or not np.array_equal(dn,dn.astype(np.uint8)):
        raise ValueError('invalid delayed counts')
    return dn.transpose(1,0,2)[:,:,[0,1,4]].astype(np.uint8)


def main():
    native=ix.base.ROOT/'native'
    panel=[(s,k) for s in range(6) for k in (-1,1)]
    samples=[]
    for s,k in panel:
        with np.load(OUT/f'replay{s}_{k}.npz') as z:
            samples.append(pack(z['dn']))
    data=np.array(samples).tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'local.cpp'
        path.write_text((native/'touch_cast_replay.cpp').read_text().replace('40000','20000'))
        exe=path.with_suffix('')
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-I',native,
                        native/'lif_core.cpp',native/'mobile_cast.cpp',path,'-o',exe],check=True)
        times=[]
        for n in range(6):
            raw=subprocess.check_output([exe,ix.base.ROOT/f'data/local/research98/seed{n}/cast'],input=data)
            x=np.frombuffer(raw,np.uint8).reshape(12,2,20000,2)
            for j,(s,k) in enumerate(panel):
                if s==n:
                    for m,folder in enumerate((SOURCE,OUT)):
                        with np.load(folder/f'{s}-AB-B+-{k}.npz') as z:
                            np.testing.assert_array_equal(x[j,m].any(1),z['trace'][:,45])
            times.append([first((a!=b).any(1)) for a,b in x])
    rows=[dict(seed=s,k=k,first=list(v),support=sum(t is not None and t<=12396 for t in v))
          for (s,k),v in zip(panel,zip(*times),strict=True)]
    (OUT/'noise.json').write_text(json.dumps(rows,indent=2))
    print([r for r in rows if any(t is not None for t in r['first'])])


if __name__=='__main__':
    main()
