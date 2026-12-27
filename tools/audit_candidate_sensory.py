"""Direct annotated sensory afferents of the 10-cell L1 motif plus A03a5."""
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]/'data'
SOURCE=ROOT/'local/l1em_public_connectome'


def main():
    panel=json.loads((ROOT/'validation/step98_thoracic_candidate.json').read_text())
    targets=set(panel['observed_cells'])|{'5904833','5297998'}
    graph=json.loads((SOURCE/'compiled/l1em_connectome_v0.json').read_text())
    cells={n['skid']:n for n in graph['neurons']}
    with tarfile.open(SOURCE/'l1em-public-snapshot-2026-11-25.tar') as t:
        raw=json.load(t.extractfile('annotations_for_skeletons.json'))
    tags={k:{raw['annotations'][str(a['id'])] for a in ann} for k,ann in raw['skeletons'].items()}
    incoming=[e for e in graph['edges'] if e['post'] in targets]
    pre={e['pre'] for e in incoming}
    if len(targets)!=12 or not pre<=tags.keys():
        raise ValueError('missing identities')
    sensory={k for k in pre if 'all sensory neurons' in tags[k]}
    if sensory!={k for k in pre if 'proprioceptive SN' in tags[k]}:
        raise ValueError('sensory sets differ')
    edges=[e for e in incoming if e['pre'] in sensory]
    for e in edges:
        k,j=e['pre'],e['post']
        print(k,cells[k]['name'],cells[k]['sign_evidence'],j,cells[j]['name'],e['contacts_by_confidence'])
    for k in ('14573136','11578922'):
        print('counterpart',k,cells[k]['name'],k in pre,'proprioceptive SN' in tags[k])
    print(len(pre),len(sensory),'presynaptic and sensory cells')
    for threshold in (1,2,3):
        n=[sum(e['contacts_by_confidence']) for e in edges if sum(e['contacts_by_confidence'])>=threshold]
        print(threshold,'minimum contacts',len(n),'edges',sum(n),'contacts')


if __name__=='__main__':
    main()
