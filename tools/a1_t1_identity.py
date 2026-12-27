"""Static A1/T1 identity crosswalk. No network steps or model changes."""
from collections import Counter
from map_thoracic_candidate import ROOT, SOURCE, digest, make_larva, baseline, json
from wave_follow import DEST


def main():
    cells = {r['skid']:r for r in json.loads(SOURCE.read_text())['neurons']}
    folder = ROOT/'data/neuromuscular'
    published = json.loads((folder/'l1_motor_map_v1.json').read_text())['projections']
    a1 = {r['neuron_id']:r for r in published if r['segment_id']=='A1'}
    muscles = json.loads((folder/'l1_neural_muscle_identity_v2.json').read_text())['mappings']
    by_fiber = {r['fiber_id']:r for r in muscles if r['segment']=='A1'}
    root = ROOT/'data/local/research98'
    for seed in range(6):
        p = root/f'seed{seed}'
        manifest = json.loads((p/'manifest.json').read_text())
        for f in ('muscles.map','thoracic.lif','body.xml','axial','cast'):
            assert digest(p/f)==manifest['files'][f]
            if f!='cast':
                assert digest(p/f)==digest(root/'seed0'/f)
        if seed:
            assert (p/'cast').read_text().splitlines()[6:]==cast
        cast = (p/'cast').read_text().splitlines()[6:]
    larva,_ = make_larva(dict(baseline()['parameters'],seed=0))
    axial,thor = larva.protocol,larva.thoracic
    assert thor.wave_only=={'T1'}
    table = (p/'muscles.map').read_text().splitlines()
    source = {int(row.split()[0]):list(map(int,row.split()[1:])) for row in table[21:71]}
    syn = [tuple(map(int,row.split()[1:3])) for row in (p/'thoracic.lif').read_text().splitlines() if row.startswith('synapse ')]
    axial_syn = [tuple(map(int,row.split()[1:3])) for row in (p/'axial').read_text().splitlines() if row.startswith('synapse ')]
    rows = []
    for i in range(50):
        label = axial.labels[i+294]
        _,skid,side = label.split(':')
        assert thor.labels[i]=='derived_thoracic_motor_identity:T1:'+label
        assert source[i+294]==[i+50,i+100]
        assert {pre for pre,post in syn if post==i}=={153}
        cell,obs = cells[skid],a1[skid]
        assert cell['name'].strip().endswith('_a1'+side[0]) and obs['side']==side
        assert 'A1' in cell['segments']
        j=int(side=='right')
        assert i+294 in map(int,cast[j].split()[2:])
        assert cast[6+j].split()[0]=='0'
        entry=dict(axial=i+294,thoracic=i,combined_t1=i+344,side=side,skid=skid,name=cell['name'].strip(),
                   synapse_type=obs['synapse_type'],targets=obs['target_muscles'],fibers=[])
        for k,m in enumerate(axial.projection.mappings):
            if m.source_node_id!=label:
                continue
            ref=by_fiber[m.fiber_id]
            assert ref['source_node_id']==label and ref['side']==side
            target,=[t for t in obs['target_muscles'] if t['number']==m.muscle_number]
            assert target['synonym']==ref['muscle']['synonym']
            item=dict(number=m.muscle_number,evidence=target['evidence'])
            for pool,seg,idx,offset in ((axial,'A1',i+294,72),(thor,'T1',i,421)):
                fid=seg+m.fiber_id[2:]
                k2,m2=next((q,v) for q,v in enumerate(pool.projection.mappings) if v.fiber_id==fid)
                assert m2.source_node_id==pool.labels[idx] and m2.side==side
                actuator=larva.body.mujoco._act_index.get(fid,-1)
                assert list(map(int,table[offset+k2].split()[:4]))==[idx,0,j,actuator]
                item[seg]=dict(fiber=fid,actuator=actuator,provenance=m2.mapping_provenance)
            entry['fibers'].append(item)
        entry['t1_premotor_contacts'] = syn.count((153,i))
        assert entry['t1_premotor_contacts']==len(entry['fibers'])
        assert axial_syn.count((13,i+294))==1
        rows.append(entry)
    missing=sorted(set(a1)-{r['skid'] for r in rows})
    fibers=[f for r in rows for f in r['fibers']]
    print('cells',Counter((r['side'],r['synapse_type']) for r in rows),'missing',missing)
    print('fibers',len(fibers),Counter(f['evidence'] for f in fibers))
    for seg in ('A1','T1'):
        print(seg,sum(f[seg]['actuator']>=0 for f in fibers),sum(any(f[seg]['actuator']>=0 for f in r['fibers']) for r in rows))
    print('left', [r['axial'] for r in rows if r['side']=='left'])
    print('right', [r['axial'] for r in rows if r['side']=='right'])
    t1=[c['name'] for c in cells.values() if 'T1' in c['segments']]
    (DEST/'a1_t1_identity.json').write_text(json.dumps(dict(rows=rows,omitted_a1=missing,t1_names=t1),indent=2))


if __name__=='__main__':
    main()
