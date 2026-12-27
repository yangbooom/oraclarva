"""Independent static audit of direct unknown local sources and ThDN annotations."""
from pathlib import Path
import json
import re
import tarfile

DATA=Path(__file__).resolve().parents[1]/'data'
ROOT=DATA/'local/l1em_public_connectome'


def main():
    graph=json.loads((ROOT/'compiled/l1em_connectome_v0.json').read_text())
    with tarfile.open(ROOT/'l1em-public-snapshot-2026-11-25.tar') as t:
        a=json.load(t.extractfile('annotations_for_skeletons.json'))
    labels={k:[a['annotations'][str(item['id'])] for item in v] for k,v in a['skeletons'].items()}
    cells={c['skid']:c for c in graph['neurons']}
    targets=set(json.loads((DATA/'validation/step98_thoracic_candidate.json').read_text())['observed_cells'])|{'5904833','5297998'}
    local=[e for e in graph['edges'] if e['post'] in targets and not cells[e['pre']]['winding_2023']
           and cells[e['pre']]['fast_sign'] is None]
    sources={e['pre'] for e in local}
    print('unknown local sources, edges, contacts',len(sources),len(local),
          sum(sum(e['contacts_by_confidence']) for e in local))
    for i in sorted(sources):
        matches=[v for v in labels[i] if re.search(
            r'glut|GABA|inhib|excit|Ach|ChAT|cholin|vGl|VGAT|aminergic|octopam|seroton|peptid|dopamin|5HT|acetyl',v,re.I)]
        if matches:
            print(i,cells[i]['name'],matches)
    for i in ('11541264','12247555'):
        print(cells[i],labels[i])
        for e in graph['edges']:
            x,y=e['pre'],e['post']
            if (y==i and cells[x]['name'].startswith('MDN')) or (x==i and (y in targets or
                    re.match('A27[kl]|A18g|Canon',cells[y]['name']))):
                print(x,cells[x]['name'],y,cells[y]['name'],sum(e['contacts_by_confidence']))


if __name__=='__main__':
    main()
