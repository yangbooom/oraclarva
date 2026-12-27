"""Static L1 candidate identity audit. Never advances a network or creates synapses."""
import argparse
import hashlib
import json
from pathlib import Path
from run_brain_odor_navigation import make_larva
from oraclarva.research_baseline import baseline

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/local/l1em_public_connectome/compiled/l1em_connectome_v0.json'
TARGET=ROOT/'data/validation/step98_thoracic_candidate.json'
PAIRS={'A08e2_a1':('12809923','8234099'),'A23a_a1':('4538738','4729046'),
       'A03a3_t3':('14242929','4538681'),'A06l_a1':('18418512','17435371'),
       'MN4':('14087339','14047945')}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    ref=ROOT/'data/validation/research_step98.json'
    bundles=ROOT/'data/local/research98'
    files=['axial','muscles.map','thoracic.lif','body.xml']
    checks={k:digest(bundles/'seed0'/k) for k in files}
    for seed in range(6):
        folder=bundles/f'seed{seed}'
        meta=json.loads((folder/'manifest.json').read_text())
        if meta['seed']!=seed or meta['reference']!=digest(ref):
            raise ValueError('wrong bundle')
        for k in files+['cast']:
            if digest(folder/k)!=meta['files'][k] or (k in checks and digest(folder/k)!=checks[k]):
                raise ValueError('bundle mismatch')
        rows=(folder/'cast').read_text().splitlines()[6:]
        if seed and rows!=cast:
            raise ValueError('seed-dependent motor targets')
        cast=rows
    larva,_=make_larva(dict(baseline()['parameters'],seed=0))
    axial,thor=larva.protocol,larva.thoracic
    table=(bundles/'seed0/muscles.map').read_text().splitlines()
    if table[0].split()[:4]!=['OLMUSCLE1','344','154','460']:
        raise ValueError('unexpected motor layout')
    lookup={int(r.split()[0]):list(map(int,r.split()[1:])) for r in table[21:71]}
    entries={}
    for name,pair in PAIRS.items():
        for side,k in enumerate(pair):
            cell=cells[k]
            lr=('left','right')[side]
            correct=(cell['name'].startswith('MN4 ') and cell['name'].endswith('_a1'+lr[0])
                     if name=='MN4' else cell['name'].startswith(name+lr[0]))
            if not correct or cell['winding_2023']:
                raise ValueError('cell identity mismatch')
            ids=[i for i,label in enumerate(axial.labels) if k in label.split(':')]
            copies=[i for i,label in enumerate(thor.labels) if k in label.split(':')]
            entries[k]=dict(name=cell['name'].strip(),side=lr,transmitters=cell['transmitters'],
                            sign_tier=cell['sign_tier'],compiled_sign=cell['fast_sign'],
                            existing_axial_id=None,derived_thoracic_copies=[])
            if name!='MN4':
                if ids or copies:
                    raise ValueError('unexpected existing interneuron')
                continue
            idx,=ids
            if len(copies)!=3 or copies[1:]!=lookup[idx]:
                raise ValueError('thoracic duplication mismatch')
            for pool,i,offset in [(axial,idx,72)]+[(thor,c,421) for c in copies]:
                label=pool.labels[i]
                (j,m),=[(j,m) for j,m in enumerate(pool.projection.mappings) if m.source_node_id==label]
                actuator=larva.body.mujoco._act_index[m.fiber_id]
                if list(map(int,table[offset+j].split()[:4]))!=[i,int(m.segment_id[1])-1,side,actuator]:
                    raise ValueError('native muscle mismatch')
                mapping=dict(id=i,label=label,fiber=m.fiber_id,actuator=actuator,source=m.mapping_provenance,
                             hold_target=label in larva.turn_hold.sources[m.segment_id,lr])
                if pool is thor:
                    entries[k]['derived_thoracic_copies'].append(mapping)
                    continue
                direct=label in larva.circuit.level_sources_by_channel['A1',lr][0]
                if direct!=(idx in map(int,cast[side].split()[2:])):
                    raise ValueError('direct target mismatch')
                incoming=[axial.labels[s.pre] for row in axial.network.outgoing for s in row if s.post==idx]
                saved=[r.split() for r in (bundles/'seed0/axial').read_text().splitlines()
                       if r.startswith('synapse ') and int(r.split()[2])==idx]
                if [axial.labels[int(r[1])] for r in saved]!=incoming:
                    raise ValueError('existing axial inputs differ')
                entries[k].update(existing_axial_id=idx,existing_mapping=mapping,
                                  direct_steering=direct,existing_axial_inputs=incoming)
    contacts=[e for e in graph['edges'] if e['pre'] in entries and e['post'] in entries]
    if len({(e['pre'],e['post']) for e in contacts})!=len(contacts) or any(sum(e['contacts_by_confidence'])<=0 for e in contacts):
        raise ValueError('duplicate or empty contact')
    return dict(schema=1,scope='observed induced subgraph only',runtime_enabled=False,
                reference_sha256=digest(ref),compiled_sha256=digest(SOURCE),bundle_sha256=checks,
                index_base=0,observed_cells=entries,observed_edges=contacts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    result=build()
    if args.write:
        TARGET.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    if json.loads(TARGET.read_text())!=result:
        raise ValueError('mapping drift')
    print(len(result['observed_cells']),len(result['observed_edges']),
          sum(sum(e['contacts_by_confidence']) for e in result['observed_edges']))
