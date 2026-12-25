"""Measure the first time an older destination can change a physical arm action."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np


def exact(a,b):
    return bool(np.array_equal(a,b))


def extract(root,scene,seed,fresh,previous):
    name=f"{scene['suite']}_t{scene['task']:02d}_i{scene['init']:02d}"
    records=[json.loads((root/'native/test'/tag/'rows'/(name+'.json')).read_text()) for tag in (fresh,previous)]
    if any(records[0][k]!=records[1][k] for k in ('weights_sha256','gpu_uuid','start_digest')):raise ValueError('Unmatched physical row '+name)
    row=dict(task=scene['task'],suite=scene['suite'],init=scene['init'],seed=int(seed),
             fresh_success=records[0]['success'],previous_success=records[1]['success'])
    with np.load(root/records[0]['trace_path']) as a,np.load(root/records[1]['trace_path']) as b:
        if min(len(a['action']),len(b['action']))<=10 or not exact(a['cut_steps'][:2],[0,10]) or not exact(b['cut_steps'][:2],[0,10]):
            row['status']='no common second launch';return row
        if not exact(b['move'][1],a['move'][0]):
            row['status']='previous displacement did not match';return row
        if not (exact(a['state'][:11],b['state'][:11]) and exact(a['z'][:11],b['z'][:11]) and
                exact(a['enriched'][:11],b['enriched'][:11]) and exact(a['action'][:10],b['action'][:10]) and
                exact(a['rgb'][a['frame_steps']<=10],b['rgb'][b['frame_steps']<=10])):
            row['status']='predecision inputs or actions differed';return row
        row['status']='exact';last=a['action'][9].astype(float);normal=a['action'][10].astype(float);stale=b['action'][10].astype(float)
        current=a['move'][1].astype(float);old=b['move'][1].astype(float)
        row['new_vs_previous_move_cosine']=float(np.dot(current,old)/max(np.linalg.norm(current)*np.linalg.norm(old),1e-9))
        row['move_difference_l2']=float(np.linalg.norm(current-old))
        for label,c in [('fresh',normal),('previous',stale)]:
            row[label+'_translation_jump']=float(np.linalg.norm(c[:3]-last[:3]))
            row[label+'_rotation_jump']=float(np.linalg.norm(c[3:6]-last[3:6]))
            row[label+'_gripper_jump']=float(abs(c[6]-last[6]))
        row['between_translation_l2']=float(np.linalg.norm(normal[:3]-stale[:3]))
        row['opposite_gripper_sign']=bool((normal[6]>0)!=(stale[6]>0))
    return row


def stats(rows):
    valid=[r for r in rows if r['status']=='exact']
    out={'pairs':len(rows),'audit':dict(Counter(r['status'] for r in rows))}
    if not valid:return out
    def v(key):return np.array([r[key] for r in valid],float)
    out['token_cosine_median']=float(np.median(v('new_vs_previous_move_cosine')))
    out['between_translation_command_l2_median']=float(np.median(v('between_translation_l2')))
    out['opposite_gripper_sign_count']=int(v('opposite_gripper_sign').sum())
    for part in ['translation','rotation','gripper']:
        f=v('fresh_'+part+'_jump');p=v('previous_'+part+'_jump')
        out[part+'_at_second_launch']={'fresh_median':float(np.median(f)),'previous_median':float(np.median(p)),
             'previous_minus_fresh_paired_median':float(np.median(p-f)),'previous_smaller':int((p<f).sum()),
             'previous_larger':int((p>f).sum()),'ties':int((p==f).sum())}
    return out


def main(root,cohort):
    folder=root/'analysis'/cohort
    plan=json.loads((folder/'comparison.json').read_text())
    rows=[]
    for name,info in plan['source_cohorts'].items():
        arms=info['deployments']
        for line in (root/name).read_text().splitlines():
            scene=json.loads(line)
            for seed,tag in arms['fixed'].items():
                row=extract(root,scene,seed,tag,arms['previous'][seed]);row['source_manifest']=name;rows.append(row)
    scopes={'all':rows,'familiar':[r for r in rows if r['suite']!='10']}
    scopes.update({suite:[r for r in rows if r['suite']==suite] for suite in ('10','spatial','goal','object')})
    added=[r for r in rows if Path(r['source_manifest']).stem=='wave3']
    if added:scopes['expansion_only_new_tasks']=added
    groups={k:stats(v) for k,v in scopes.items()}
    with (folder/'destination-first-fork.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=dict.fromkeys(k for row in rows for k in row));writer.writeheader();writer.writerows(rows)
    (folder/'destination-first-fork.json').write_text(json.dumps({'groups':groups,
        'cohort':cohort,'perturbation':'Reuse the preceding predicted relative latent displacement at control 10, with the same currently observed chunk origin.',
        'scope':'Post-fit first-boundary mechanism on stored native trajectories. Each row is one task, initial state and training seed. Translation and rotation jumps use Euclidean norms in policy action coordinates. A camera comparison checks all stored RGB images through the fork and the full sequence of stored encoder states. Mediator efficacy is not identified by this comparison.'},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--cohort',default='control_pilot');a=p.parse_args();main(a.root,a.cohort)
