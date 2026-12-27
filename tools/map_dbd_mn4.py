"""Resolve historical MN4 placeholders against Step 98 without activating contacts."""
import hashlib
import json
from pathlib import Path

DATA=Path(__file__).resolve().parents[1]/'data'
PANEL=DATA/'validation/step98_thoracic_candidate.json'
SOURCE=DATA/'local/l1em_public_connectome/compiled/l1em_connectome_v0.json'
LEGACY=DATA/'connectome/l1_dbd_motor_feedback_v0.json'
OUTPUT=DATA/'validation/step98_dbd_mn4.json'


def resolve(graph,panel,legacy):
    cells={c['skid']:c for c in graph['neurons']}
    pairs=[]
    for side,pre,post in [('left','13671419','14087339'),('right','6195521','14047945')]:
        [old]=[e for e in legacy['connections'] if e['post']==f'unmapped_motor_identity:MN4:A1:{side}']
        motor=panel['observed_cells'][post]
        mapping=motor['existing_mapping']
        [edge]=[e for e in graph['edges'] if e['pre']==pre and e['post']==post]
        if (old['pre']!=f'proprioceptor:dbd:A1:{side}' or old['executable'] or
            cells[pre]['name'].strip()!='dbd_a1'+side[0] or cells[pre]['fast_sign']!=1 or
            motor['name']!=cells[post]['name'] or motor['side']!=side or
            mapping['label']!=f'motor_identity:{post}:{side}' or
            mapping['fiber']!=f'A1:{side}:M4:LL1' or
            sum(edge['contacts_by_confidence'])!=old['synaptic_contacts']):
            raise ValueError('inconsistent source or motor identity')
        pairs.append(dict(side=side,pre=pre,post=post,legacy=old['post'],
                          contacts=old['synaptic_contacts'],axial_id=mapping['id'],
                          actuator=mapping['actuator'],fiber=mapping['fiber']))
    return pairs


def build():
    panel=json.loads(PANEL.read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=panel['compiled_sha256']:
        raise ValueError('source mismatch')
    pairs=resolve(json.loads(SOURCE.read_text()),panel,json.loads(LEGACY.read_text()))
    return dict(schema=1,runtime_enabled=False,index_base=0,scope='A1 only, same contacts counted once',
                legacy_sha256=hashlib.sha256(LEGACY.read_bytes()).hexdigest(),
                panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),pairs=pairs)


if __name__=='__main__':
    OUTPUT.write_text(json.dumps(build(),indent=2)+'\n')
