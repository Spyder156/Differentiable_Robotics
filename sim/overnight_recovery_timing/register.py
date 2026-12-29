"""Register a single-retry two-opportunity study reusing the exact earlier native assignments."""
import hashlib,json,sys,time
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def run(early,root):
    root.mkdir(exist_ok=True,parents=True)
    if (root/'protocol.json').exists():return
    rows=[json.loads(x) for x in (early/'cases.jsonl').read_text().splitlines()]
    parent=json.loads((early/'inputs/protocol.json').read_text());sources={v['key']:v for v in parent['sources']}
    for r in rows:
        cond=sources[r['case']]['targets'][r['target_idx']];r['late_decision']=cond['decision'];assert r['early_decision']==cond['close']-6<r['late_decision']
    for split in ('cal','test'):
        d=root/split;d.mkdir(exist_ok=True);subset=[r for r in rows if r['split']==split];assert len(subset)==(36 if split=='cal' else 54)
        (d/'cases.jsonl').write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in subset))
    (root/'cases.jsonl').write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in rows))
    put(root/'protocol.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),cal=36,test=54,registered_early_case_sha=sha(early/'cases.jsonl'),early_protocol=sha(early/'protocol.json'),early_adapter_amendment=sha(early/'adapter_amendment.json'),cases=sha(root/'cases.jsonl'),native_actor=sha(early/'inputs/code/recovery_native.py'),reference_registry=sha(early/'native_actor_registry.json'),source_code=sha(Path(__file__).with_name('collect_late.py')),
        design='Two opportunities on the same untouched native continue path. Early is six controls before annotated source jaw closure. Late is the original source grasp/lift decision. The choices are early retry, with no later call, or wait, then decide late retry versus carry. At most one retry. Only one new terminal future per exact state, for late retry; the unchanged previously executed carry and early retry are reused. Late sensor data are unavailable when choosing early. Native pre-late history is checked against the previous complete carry path. Whole source tasks and official layouts as in the prior protocol. All fresh early and late test outcomes embargoed until both independently sealed policy choices. No tuning on test outcomes.'))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
