"""Matched timing contrasts. Loss covers all nine targets, including shared ones."""
from dan_i1_progress import audit,DEST,json,np
from check_dan_i1 import reversal

EDGES=(0,240,270,271,272,300,720)


def epochs(records):
    rows=[]
    for cycle in range(3):
        r=[v for v in records if v['cycle']==cycle]
        vals=[]
        for a,b in zip(EDGES,EDGES[1:]):
            parts=[v for v in r if a<=v['start']<b]
            if not parts or [v['start'] for v in parts]+[b]!=[a]+[v['end'] for v in parts]:
                raise ValueError('incomplete epoch')
            vals.append(sum(v['loss'] for v in parts))
        rows.append(vals)
    return np.array(rows)


def main():
    cols=json.loads((DEST.parent/'crossed_weights98/manifest.json').read_text())['columns']['i']
    arms=('forward','backward','unpaired')
    data={a:audit(a,cols) for a in arms}
    loss={}
    for s in range(6):
        records={a:json.loads((DEST/f'{s}_{a}.json').read_text())['records'] for a in arms}
        def prefix(a):
            return [v for v in records[a] if v['cycle']==0 and v['end']<=270]
        assert prefix('backward')==prefix('unpaired')
        for a in arms:
            loss.setdefault(a,[]).append(epochs(records[a]))
    result={'edges':EDGES,'loss':{a:np.asarray(v).tolist() for a,v in loss.items()}}
    for a in arms:
        print(a,np.mean(loss[a],axis=0).round(5))
    for odor in 'BA':
        def delta(a):
            return [x['readout'][odor]-y['readout'][odor] for x,y in zip(data[a],data['unpaired'])]
        result[odor]=reversal(delta('forward'),delta('backward'))
        print(odor,result[odor])
    (DEST/'epochs.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
