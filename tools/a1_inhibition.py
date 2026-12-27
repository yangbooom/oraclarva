"""Direct and slow inhibition in the four A1 timing exceptions."""
from replay_a1_sensor import OUT,ix,Path,json,np,tempfile,subprocess


def main():
    rows=[r for r in json.loads((OUT/'sensor5.json').read_text()) if not r['exact']]
    assert len(rows)==4
    folder=ix.base.ROOT/'data/local/research98/seed4'
    edges={l for l in (folder/'axial').read_text().splitlines() if l.startswith('synapse ') and l.split()[2]=='13'}
    assert edges=={'synapse 3 13 4e-09 inhibitory 0','synapse 19 13 4e-09 inhibitory 0',
                   'synapse 5 13 1.8e-09 excitatory 570'}
    assert (folder/'axial.bridge').read_text().splitlines()[4]=='3 2.0 4e-09'
    with tempfile.TemporaryDirectory() as tmp:
        exe=ix.base.build(Path(tmp),driver='a1_inhibition')
        for r in rows:
            a,s,o,g,k=r['key']
            assert s==4
            with np.load(OUT/f'{a}-{s}-{o}-{g}-{k}.npz') as z:
                raw=subprocess.check_output([exe,folder],input=z['trace'].tobytes())
            flags=np.frombuffer(raw,np.uint8).reshape(20000,16)
            r['masks']=[np.flatnonzero(col).tolist() for col in flags.T]
            assert r['masks'][0]==r['a1']
            print(r['key'],r['masks'][:8])
    (OUT/'inhibition.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
