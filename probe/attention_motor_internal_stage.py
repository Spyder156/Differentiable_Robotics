"""Enroll and acquire the same registered demonstration episodes for the three flow experts."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,sys
from pathlib import Path

def roster(source,protocol):
    source=json.loads(source.read_text()); native=json.loads(protocol.read_text())['native_to_public_ids']
    groups=defaultdict(list)
    for split in ('train','validation'):
        for f in source[split+'_files']:
            _,task,eid=Path(f).stem.split('_');groups[split,int(task)].append(int(eid))
    # Independent held roster from previously frozen demonstration partition.
    for suite,ids in native.items():
        if suite=='10':continue
        for t in ids[6:]:
            pool=[]
            for p in sorted(Path('/media/raghav/HardDrive1/ActionTokenisation/care_study/motor/foundation/calibration').glob(f'*_{t}_*.npz')):
                pool.append(int(p.stem.split('_')[-1]))
            groups['held',t]=pool
    rows=[]
    for (split,task),ids in sorted(groups.items()):
        ordered=sorted(ids,key=lambda i:hashlib.sha256(f'flowhistory:{i}'.encode()).digest())
        for eid in ordered[:8 if split=='train' else 2]:
            rows.append(dict(id=eid,task=task,split=split))
    return rows

if __name__=='__main__':
    if len(sys.argv)>1:
        r=Path(sys.argv[1]); print(json.dumps(roster(r/'goal_fit/source.json',r/'goal_protocol.json')));sys.exit()
    import acquire
    root=Path('/workspace/attention_internal');acquire.ROOT=root
    rows=json.loads((root/'roster.json').read_text());(root/'data').mkdir(exist_ok=True)
    acquire.fetch('meta/tasks.jsonl',root/'public_tasks.jsonl')
    with ThreadPoolExecutor(8) as ex:
        for i,_ in enumerate(ex.map(acquire.panel,rows),1):
            if i%20==0:print(i,len(rows),flush=True)
    (root/'data.ready').write_text(str(len(rows)))
