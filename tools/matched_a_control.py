"""Check archived first-slot nonplastic trials against the exact naive graph."""
from matched_a import DEST,SOURCE,ix,np,json
from verify_matched_movement import stats,components


def main():
    folder=ix.FIRST/'intact/learning_off'
    report=json.loads((DEST/'report.json').read_text())['center']
    control={}
    for odor in 'AB':
        mirrors=[]
        for s in range(6):
            base=ix.base.ROOT/f'data/local/research98/seed{s}'
            assert ix.base.verify(base)['seed']==s
            graph=ix.base.digest(base/'brain.olb')
            ref=json.loads((folder/f'{s}.json').read_text())
            assert ref['seed']==s and not any(ref['changed_weights'].values())
            pair=[]
            for k in (-1,1):
                trials=[]
                for g in ('A+','B+'):
                    r,=[t for t in ref['trials'] if (t['group'],t['odor'],t['sign'])==(g,odor,k)]
                    assert r['graph']==graph
                    with np.load(folder/f'seed{s}'/f'{g}{odor}_{k}.npz') as z:
                        x=z['trace']
                    assert x.shape==(20000,46) and components(x)['center']==r['displacement_y_um']
                    trials.append(x)
                np.testing.assert_array_equal(*trials)
                pair.append(components(trials[0])['center'])
            mirrors.append(pair[1]-pair[0])
        change={arm:stats(np.array(v['orders'])-np.array(mirrors)[:,None]) for arm,v in report['arms'][odor].items()}
        control[odor]=dict(naive=mirrors,change=change)
        print(odor,[(arm,round(v['mean'],3),v['positive']) for arm,v in change.items()])
    (DEST/'control.json').write_text(json.dumps(control,indent=2))


if __name__=='__main__':
    main()
