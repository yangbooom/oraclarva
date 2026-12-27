"""Read-only name/annotation and directed L1 contact audit for the EL candidate."""
from collections import Counter
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome'


def main():
    with tarfile.open(ROOT/'l1em-public-snapshot-2026-11-25.tar') as archive:
        annotations = json.load(archive.extractfile('annotations_for_skeletons.json'))
        names = json.load(archive.extractfile('neuron_names.json'))['names']
    labels = {k:{annotations['annotations'][str(x['id'])] for x in v}
              for k,v in annotations['skeletons'].items()}
    compiled = json.loads((ROOT/'compiled/l1em_connectome_v0.json').read_text())
    cells = {n['skid']:n for n in compiled['neurons']}
    patterns = dict(J=r'Jaam-[123]|^A12(?:p|g|c3)', E=r'^A08e[123]',
                    S=r'Saaghi-[123]|^A06[lef]', P=r'^(dbd|vbd)', M=r'^MN')
    groups = {}
    for key,pattern in patterns.items():
        ids = {k for k,v in names.items() if re.search(pattern,v,re.I)}
        groups[key] = {k for k in ids if re.search('a1[lr]',names[k],re.I)}
        if key in 'JES':
            print(key,'other segments',sorted(names[k] for k in ids-groups[key]))
            print(key,'A1',sorted((k,names[k]) for k in groups[key]))
            print(Counter((cells[k]['sign_tier'],cells[k]['fast_sign'],cells[k]['winding_2023'])
                          for k in groups[key]))
    if not all({'EL neurons Chris','EL paper splitA1 neurons'} <= labels[k] for k in groups['E']):
        raise ValueError('EL marker mismatch')
    for src,dst in ('PJ','PE','JE','ES','SM','EM'):
        edges = Counter()
        for e in compiled['edges']:
            a,b = e['pre'],e['post']
            if a in groups[src] and b in groups[dst]:
                edges[a,b] += sum(e['contacts_by_confidence'])
        def side(k):
            return re.search('a1([lr])',names[k],re.I)[1].lower()
        print(src+dst,len(edges),sum(edges.values()),
              sum(n for (a,b),n in edges.items() if side(a)!=side(b)),edges.most_common(1))


if __name__=='__main__':
    main()
