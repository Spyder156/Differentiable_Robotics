"""Register the full remaining LIBERO-90 camera-goal roster before native capture."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,obj):
    data=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)
    if p.exists():
        if p.read_text()!=data:raise ValueError('Registration drift '+str(p))
    else:
        tmp=p.with_suffix('.part');tmp.write_text(data);tmp.replace(p)


def register(root):
    first=root/'closed_reach';out=root/'confirm_reach';out.mkdir(exist_ok=True)
    old=json.loads((first/'protocol.json').read_text());native=json.loads((first/'native_lock.json').read_text())
    catalog_file=root.parent/'dec28_servo/task_metadata.json';cat=json.loads(catalog_file.read_text())
    assert sum(k.startswith('90:') for k in cat)==90
    prior=sorted({r['suite']+':'+str(r['task']) for r in old['cases']});assert len(prior)==22
    source=sorted(k for k in cat if k.split(':')[0] in ('spatial','object','goal'));assert len(source)==30
    remain=[i for i in range(90) if '90:'+str(i) not in prior];assert len(remain)==78
    ordered=sorted(remain,key=lambda i:hashlib.sha256(f'visual-servo-confirmation/967421/{i}'.encode()).digest())
    source_demos=sorted(json.loads((root.parent/'dec27_repr/design.json').read_text())['splits']['train'],key=lambda d:d['id'])
    cases=[];checks={}
    for index,i in enumerate(ordered):
        s=cat[f'90:{i}'];rng=np.random.default_rng(813002+i);donor=source_demos[int(rng.integers(len(source_demos)))]
        init=[3,16,31,44][index%4]
        bands=[(0,0),(1,1)] if index%2==0 else [(0,1),(1,0)]
        if (index//2)%2:bands.reverse()
        goals=[]
        for b1,b2 in bands:
            a=int(rng.integers(8));b=(a+int(rng.choice([-2,-1,1,2])))%8;j=1+8*b1+a;k=1+8*b2+b;goals.append([j,j,k,k])
        case=dict(key=f'90_t{i:02}_i{init:02}',suite='90',task=i,init=init,donor=donor['file'],history_ticks=int(rng.integers(16,49)),goals=goals,bands=bands)
        cases.append(case)
        checks[str(i)]={**{k:s[k] for k in ['normalized','scene','instruction','filename','bddl_sha']}}
        for ref,group in [('source',source),('previous_test',prior),('within_confirmation',[f'90:{j}' for j in remain if j!=i])]:
            checks[str(i)][ref]={k:[j for j in group if cat[j][v]==s[v]] for k,v in [('same_words','normalized'),('same_bddl_bytes','bddl_sha'),('same_filename','filename'),('same_scene_label','scene')]}
    counts={ref:{k:sum(bool(v[ref][k]) for v in checks.values()) for k in ('same_words','same_bddl_bytes','same_filename','same_scene_label')} for ref in ('source','previous_test','within_confirmation')}
    write(out/'roster.json',dict(items=checks,counts=counts,train_ids=source,prior_ids=prior,all_confirm_ids=remain,
        distinct_instructions=len({v['normalized'] for v in checks.values()}),distinct_scenes=len({v['scene'] for v in checks.values()}),catalog=sha(catalog_file),
        scene_definition='LIBERO filename prefix preceding task words, e.g. KITCHEN_SCENE3. Source suites without a scene prefix use their benchmark folder. This label is coarser than native physics and exact visual equality is tested by image and state fingerprints.'))
    write(out/'protocol.json',dict(cases=cases,commands_xy=old['commands_xy'],arms=['dino','inertia','replay'],roster=sha(out/'roster.json'),
        primary='Signed INERTIA minus DINO final 3D Euclidean hand-to-goal error in millimetres. Average both goals in each of 78 official task IDs, equal weight each task. Paired 95% percentile interval from 20,000 task bootstrap draws, RNG 234712.',
        secondary='Within 10mm then 3mm paired success difference, per-step mean hand error and medians/75th/90th/95th/max across all goals, both encoder errors on every task and 5 worst endpoints/failures per model. Additional descriptive 10th–90th errors/angles or source-tangent diagnostics do not replace primary.',
        independence='Report distinct normalized-instruction and distinct numbered-scene-family paired cluster bootstrap with 20,000 draws, preserving target-task weights. Also equal-group means, leave-one-family-out and crossed two-way pigeonhole bootstrap as sensitivity. A family carries its shared tasks and their two goals, never resample individual frames/goals for primary inference. Distinguish different BDDL files from different instructions.',
        acquisition='One preassigned new native init per task, chosen in hash-balanced round-robin over 3,16,31,44. Each task has exactly two prespecified goal paths: four 8-tick decisions, first two commands equal, last two equal, turns 45 or 90 degrees. Every amplitude band small-small, large-large, small-large and large-small occurs on exactly 39 goals. Source donor history and goals sampled without scores or target actions. Complete all native arms including duplicate privileged reference replay.',
        estimator_scope='Full remaining 78 LIBERO-90 task identifiers excluding the previous 12. There are no unseen-task exclusions or result-dependent replacements. Record any missing tasks/causes and full/complete denominators. This is native image-goal planar reaching, not completion of the verbal manipulation instructions.',
        hypothesis_origin='The earlier 22-task study showed higher 10mm hit rate but its primary final-mm interval included zero. This study prospectively tests the same primary on new task IDs and fresh physical states. The previous result remains unchanged.',
        source='240 original source states ×5 native actions used, with 60 source-only calibration states ×5 actions. Existing 16 nearest source choices, original DINO and v1c FP32, same source-whitened 17×32 FP16 cell codec, same command table and pure visual feedback. Newly assigned languages, native state, and reference commands cannot enter a policy.',
        prior_protocol=sha(first/'protocol.json'),prior_results=sha(first/'results.json'),bank=sha(first/'bank.npz'),camera_runtime=native['camera'],
        servo=sha(Path(__file__).with_name('closed_reach.py')),native_source=sha(Path(__file__).with_name('confirm_reach_native.py')),registration=sha(Path(__file__))))
    print('Registered',len(cases),'tasks and',2*len(cases),'goals',sha(out/'protocol.json'),counts)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);register(p.parse_args().root)

