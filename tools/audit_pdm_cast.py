"""Inspect named L1 contacts, without assuming they generate casts."""
from collections import Counter
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/compiled'


def main():
    c=json.loads((ROOT/'l1em_connectome_v0.json').read_text())
    cells={n['skid']:n for n in c['neurons']}
    w=Counter()
    for e in c['edges']:
        w[e['pre'],e['post']]+=sum(e['contacts_by_confidence'])
    for src,dst in [(r'PDM-DN_',r'SEZ-DN1_'),(r'SEZ-DN1_',r'A27h_a[1-9][lr]'),
                    (r'SEZ-DN1_',r'T01d1_t3[lr]'),(r'T01d1_t3[lr]',r'MN.*_a1[lr]')]:
        rows=[(a,b,n) for (a,b),n in w.items() if re.match(src,cells[a]['name']) and
              re.match(dst,cells[b]['name'])]
        print(src,dst,len(rows),sum(n for a,b,n in rows))
        for a,b,n in sorted(rows):
            print(a,cells[a]['name'],cells[a]['sign_tier'],cells[a]['fast_sign'],b,cells[b]['name'],n)


if __name__=='__main__':
    main()
