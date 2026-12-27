"""Descriptive decomposition of uniform-subtracted 1–3 s contrasts."""
import json
import numpy as np
from indexed_signal import DEST, summarize


def split(rows):
    def index(group):
        out = {(r['seed'],r['slot'],r['group'],r['odor']):r for r in rows[group]}
        if len(out)!=48 or len(rows[group])!=48:
            raise ValueError('incomplete panel')
        return out
    blank,triangle=index('blank'),index('triangle')
    values = {}
    for phase,bin_id in [('up',1),('down',2)]:
        adjusted = []
        for key,r in triangle.items():
            a,b = r['bins_hz'][bin_id],blank[key]['bins_hz'][bin_id]
            net = {k:a[k]-b[k] for k in a}
            net['valence']=net['app']-net['av']
            adjusted.append(dict(r,**net))
        values[phase] = summarize(adjusted,['valence','PDM-DN','forward'])
    ref = summarize(rows['triangle_net'],['valence','PDM-DN','forward'])
    for name in ref:
        for odor in ref[name]:
            up,down=[np.array(values[p][name][odor]['delta']) for p in ('up','down')]
            np.testing.assert_allclose((up+down)/2,ref[name][odor]['delta'],atol=1e-12,rtol=0)
    return values


if __name__=='__main__':
    output = split(json.loads((DEST/'rows.json').read_text()))
    (DEST/'slopes.json').write_text(json.dumps(output,indent=2))
    for phase,v in output.items():
        for k in ('valence','PDM-DN'):
            print(phase,k,[(m,v[k][m]['mean'],v[k][m]['negative']) for m in ('A','B','combined')])
