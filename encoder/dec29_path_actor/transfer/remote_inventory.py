"""Compare every scored remote trace and fitted head with the durable local archive."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); expected=2352
def sha(p):
    v=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):v.update(b)
    return v.hexdigest()
traces=sorted((root/'test').glob('*.npz'));receipts=sorted((root/'receipts').glob('*.json'))
assert len(traces)==len(receipts)==expected
weights=[*sorted((root/'regimes/quarter/models').glob('*.pt')),*sorted((root/'regimes/half/models').glob('*.pt'))]
assert len(weights)==18
files=[*traces,*receipts,*weights,*[p.with_suffix('.json') for p in weights],root/'protocol.json',root/'lock.json',root/'native.complete']
h=hashlib.sha256()
for p in sorted(files):
    digest=sha(p)
    if p.parent.name=='test':assert digest==json.loads((root/'receipts'/(p.stem+'.json')).read_text())['sha256']
    h.update((digest+'  '+str(p.relative_to(root))+'\n').encode())
print(json.dumps(dict(physical=len(traces),fit_weights=len(weights),files=len(files),sha256=h.hexdigest())))
