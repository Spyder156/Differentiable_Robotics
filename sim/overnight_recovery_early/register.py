"""Regenerate the canonical native engine with only the predecision observation start adjusted."""
from pathlib import Path
import hashlib,json,shutil,sys,time
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
def register(b,r):
    old=b/'recovery_replication';third=b/'recovery_third';p=json.loads((old/'protocol.json').read_text())
    ex=set(p['prior_calibration_and_utility_layouts']+p['official_layouts']+p['source_reference_layouts']+[json.loads((third/'protocol.json').read_text())['layout']])
    salt='prospective-preclosure-images-v1';test=sorted(set(range(50))-ex,key=lambda i:hashlib.sha256(f'{salt}/{i:02d}'.encode()).hexdigest())[:2]
    assert not ex&set(test) and len(test)==2
    r.mkdir(parents=True,exist_ok=True)
    if (r/'protocol.json').exists():return
    shutil.copytree(old/'inputs',r/'inputs',dirs_exist_ok=True);(r/'code').mkdir(exist_ok=True)
    source=r/'inputs/code/recovery_native.py';canon=source.read_text()
    token='begin=max(0,c["grasp"]-36)';replacement='begin=max(0,min(c["grasp"]-36,c["decision"]-19))'
    assert canon.count(token)==1;(r/'code/early_native.py').write_text(canon.replace(token,replacement))
    spec=json.loads((r/'inputs/recovery/protocol.json').read_text());physical=json.loads((r/'inputs/protocol.json').read_text());cond={x['key']:x for x in physical['sources']}
    cases=[];modes=('nominal','offset_near','offset_far')
    for split,inits in [('cal',[35,36]),('test',test)]:
        part=r/split;part.mkdir(exist_ok=True)
        rs=[]
        for name,meta in spec['tasks'].items():
            if split=='cal' and meta['heldout']:continue
            for i in inits:
                group=f'{name}_i{i}';seed=int(hashlib.sha256(('outcome-recovery/'+group).encode()).hexdigest()[:8],16);prior=cond[meta['source_case']]['targets'][meta['target_idx']]
                for mode in modes:
                    rs.append(dict(id=f'{group}_{mode}',group=group,task_name=name,init=i,mode=mode,seed=seed,split=split,
                         case=meta['source_case'],target_idx=meta['target_idx'],heldout=meta['heldout'],source_close=int(prior['close']),early_decision=int(prior['close'])-6))
        assert len(rs)==(36 if split=='cal' else 54)
        (part/'cases.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rs));cases+=rs
    (r/'cases.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in cases))
    put(r/'native_actor_registry.json',dict(inputs={str(p.relative_to(r/'inputs')):sha(p) for p in sorted((r/'inputs').rglob('*')) if p.is_file()},canonical=sha(source),applied=sha(r/'code/early_native.py'),only_changed_expression=[token,replacement],carry='Source reference command tape.',retry='Exact existing reference-based retraction, image template matching, servo and replay. Branch invokes it at nominal source close minus six.'))
    put(r/'protocol.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),calibration_layouts=[35,36],prior_and_reference_layouts=sorted(ex),fresh_layouts=test,layout_rule=f'first two SHA256 {salt}/two-digit official integer 0..49 after excluding all previous recovery calibration, test, replication, third and source-reference layouts',cal=36,test=54,modes=modes,source_close_offset=-6,sensor_history=20,
        cases=sha(r/'cases.jsonl'),actor_registry=sha(r/'native_actor_registry.json'),collector=sha(Path(__file__).with_name('collect_early.py')),six_source_tasks=[k for k,v in spec['tasks'].items() if not v['heldout']],qualification='Same source-assisted phase, approached target, actuation tape, physical perturbation seed and nominal control sequence across three observed position conditions. Offsets perturb true object placements. Measured q, jaw and images can differ. Both native futures independently replay the physical history. Held-out action returns embargoed until 54 sets of gate predictions are fixed. Frozen upstream models have their prior robot exposure; no claim of novel task identities in all nine.'))
    print('cal=36, test=54, test layouts',test)
if __name__=='__main__':register(Path(sys.argv[1]),Path(sys.argv[2]))
