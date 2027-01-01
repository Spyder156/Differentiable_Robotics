"""Distribute locked task/layout groups across workers in a balanced, outcome-independent order."""
from collections import defaultdict,deque
import hashlib,json
from pathlib import Path

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/attention_arrival')
HERE=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()

def freeze():
    protocol=ROOT/'protocol.json';s=json.loads(protocol.read_text());queues={}
    for split,cases in s['forks'].items():
        by=defaultdict(list)
        for c in cases:by[c['group']].append(c)
        tasks=defaultdict(list)
        for group,rows in by.items():
            c=rows[0];tasks[(c['suite'],c['task'])].append(dict(split=split,group=group,cases=rows))
        for t,rows in tasks.items():rows.sort(key=lambda x:key('arrival/native/timing/'+x['group']))
        ordered=[]
        while any(tasks.values()):
            for t in sorted(tasks,key=lambda t:key('arrival/native/balance/'+str(t))):
                if tasks[t]:ordered.append(tasks[t].pop(0))
        queues[split]=deque(ordered)
    groups=[]
    while any(queues.values()):
        for split in ('test','fit','fit','validation','fit'):
            if queues[split]:groups.append(queues[split].popleft())
    spec=dict(groups=groups,arms=s['arms'],protocol=sha(protocol),native=sha(HERE/'native.py'),
              adapter_code=sha(HERE/'adapter.py'),parent=json.loads((ROOT/'fit_complete.json').read_text())['parent'],
              note='One full physical case group is assigned per free environment. Within-instruction group order is fixed by SHA. Each round covers all instructions before repeating any. Source input-delay uses a four-tick FIFO of prior requested native commands for the eight prespecified controls, never the revised adapter output or future actions.')
    for family in ('arrival','stale'):
        file=ROOT/'fit'/(family+'_11.pt');spec[family]=sha(file);assert spec[family]==json.loads(file.with_suffix('.json').read_text())['sha']
    out=ROOT/'native/deployment.json';out.parent.mkdir(parents=True,exist_ok=True);payload=(json.dumps(spec,indent=2,sort_keys=True)+'\n').encode()
    if out.exists():assert out.read_bytes()==payload
    else:out.write_bytes(payload)
    print({k:len(v) for k,v in s['forks'].items()},sha(out))
if __name__=='__main__':freeze()
