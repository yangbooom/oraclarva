"""Use the same paired movement assay with four relay outputs ablated at recall."""
import hjk_movement as assay
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
import json


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    dest=assay.DEST.parent/'relay_movement98'
    dest.mkdir(exist_ok=True)
    assay.DEST=dest
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root=Path(tmp)
        exe=assay.ix.base.build(root,counter=True,thin=True)
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                if (dest/f'{s}.json').exists():
                    continue
                work=root/str(s)
                work.mkdir()
                trials=list(assay.prepare(work,s,cut_forward=True))
                jobs.append(pool.submit(assay.run,(exe,work,s,trials)))
            for job in jobs:
                job.result()
    result=assay.report()
    assert result['changes']==96
    for metrics in result['scores'].values():
        metrics['cut']=metrics.pop('restored')
    result['effect_definition']='original minus cut'
    (dest/'report.json').write_text(json.dumps(result,indent=2))
    print(result['scores']['center'],result['different'])
