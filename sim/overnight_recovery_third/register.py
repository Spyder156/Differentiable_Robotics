"""Predeclare a third independent common layout on nine instructions, without looking at new runs."""
import argparse,hashlib,json,shutil,time
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def dump(path,data):path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')

def run(parent,dest):
    prior=json.loads((parent/'protocol.json').read_text())
    excluded=set(prior['prior_calibration_and_utility_layouts']+prior['official_layouts']+prior['source_reference_layouts'])
    seed_string='unseen-recovery-physical-third-v1'
    layout=min(set(range(50))-excluded,key=lambda i:hashlib.sha256(f'{seed_string}/{i:02d}'.encode()).hexdigest())
    physical=json.loads((parent/'inputs/protocol.json').read_text());controllers=json.loads((parent/'inputs/recovery/protocol.json').read_text())
    rows=[]
    for name,meta in controllers['tasks'].items():
        group=f'{name}_i{layout}';seed=int(hashlib.sha256(('outcome-recovery/'+group).encode()).hexdigest()[:8],16)
        for mode in physical['modes']:
            rows.append(dict(id=f'{group}_{mode}',group=group,task_name=name,init=layout,mode=mode,seed=seed,split='third',case=meta['source_case'],target_idx=meta['target_idx'],heldout=meta['heldout']))
    assert len(rows)==len({r['id'] for r in rows})==45
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'protocol.json').exists():return
    assert not any((dest/'prefix').glob('*.npz'))
    shutil.copytree(parent/'inputs',dest/'inputs',dirs_exist_ok=True)
    dump(dest/'native_actor_registry.json',dict(input_sha256={str(p.relative_to(parent/'inputs')):sha(p) for p in sorted((parent/'inputs').rglob('*')) if p.is_file()},carry='Continue same source-matched stored action tape.',decision='Original reference-aligned image retry, original fixed decision moment and controller, with actual gripper/proprio.',prior_native_protocol=sha(parent/'protocol.json'),prior_gate_registry=sha(parent/'model_hashes.json'),source_layouts=sorted(excluded)))
    (dest/'cases.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    dump(dest/'protocol.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),layout=layout,excluded_layouts=sorted(excluded),choice_rule=f'minimum SHA256 of {seed_string}/two-digit official init index among 0..49 after all exclusions',tasks=9,conditions=physical['modes'],observations=45,futures=90,case_registry=sha(dest/'cases.jsonl'),actors=sha(dest/'native_actor_registry.json'),collector=sha(Path(__file__).with_name('native.py')),decision_information='Only the last 20 external and wrist images, measured q, applied previous command, ticks and instruction through the preannotated decision are released to fitters. No condition label into gate. No cross-episode alignment. Prefix and first physical state digests retained. Branch labels embargoed until models agent freezes all 45 decisions. No training or checkpoint selection from this panel.',generalization='One common native layout across nine already studied task identities; three untrained by the original recovery learner. Held-out layouts and perturbation realizations, with legacy controller, source annotation and task-specific reference unchanged.'))
    print(layout,len(rows))
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
