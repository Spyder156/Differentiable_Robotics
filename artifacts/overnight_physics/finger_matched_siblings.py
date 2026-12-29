"""Measure bilateral finger-trajectory overlap in realized, opposite-return physical siblings."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

TOLERANCES_MM=(.1,.25,.5,1.,2.)
WRIST_GATE=dict(max_all_20_each_finger_mm=1.,minimum_pairs=12,minimum_independent_nominal_layouts=6,minimum_instruction_names=4)
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def spread(x):
    if not len(x):return None
    v=np.array(x,dtype=float);return dict(min=float(v.min()),median=float(np.median(v)),max=float(v.max()))
def native_label(base,cohort,Key,t):
    name=Key.split('/')[-1]
    folder=base/'evidence/recovery/branches/test' if cohort=='original' else base/'encoder_ablation/recovery_replication/branches'
    with np.load(folder/(name+'_carry.npz')) as f:
        target=int(f['truth_target']);g=bool(f['truth_grasp'][t,target]);rise=float(f['truth_positions'][t,target,2]-f['truth_z0'][target])
        return dict(name=str(f['truth_objects'][target]),bilateral=g,rise_mm=1000*rise,held_25mm=bool(g and rise>=.025))
def scope(rows):
    def counts(v):
        return dict(pairs=len(v),distinct_instruction_names=len({r['instruction'] for r in v}),distinct_nominal_layouts=len({(r['instruction'],r['init']) for r in v}),
                    changed_exterior_20_frame_sequences=sum(r['exterior_changed_frames']>0 for r in v),different_bilateral_grasp=sum(r['opposite_bilateral_grasp'] for r in v),different_held_25mm=sum(r['opposite_held_25mm'] for r in v))
    return dict(**counts(rows),thresholds_mm={str(t):counts([r for r in rows if r['twenty_tick_max_absolute_mm']<=t]) for t in TOLERANCES_MM},
        twenty_tick_max_absolute_mm=spread([r['twenty_tick_max_absolute_mm'] for r in rows]),twenty_tick_rms_mm=spread([r['twenty_tick_rms_mm'] for r in rows]),
        decision_only_max_absolute_mm=spread([max(map(abs,r['decision_delta_joint_mm'])) for r in rows]),
        decision_only_threshold_counts_mm={str(t):counts([r for r in rows if max(map(abs,r['decision_delta_joint_mm']))<=t]) for t in TOLERANCES_MM},
        decision_absolute_mm_by_joint=[spread([abs(r['decision_delta_joint_mm'][j]) for r in rows]) for j in range(2)],
        twenty_tick_rms_mm_by_joint=[spread([r['twenty_tick_rms_by_joint_mm'][j] for r in rows]) for j in range(2)],
        changed_frames=spread([r['exterior_changed_frames'] for r in rows]),mean_exterior_pixel_difference_0_255=spread([r['mean_absolute_exterior_pixel_difference_0_255'] for r in rows]))
def run(h):
    base=h/'encoder_ablation';old=base/'recovery_credit';rep=base/'recovery_replication';fork=base/'modality_fork'
    pred=read(fork/'predictions.json');ids=pred['ids'];meta=pred['rows'];nom=pred['nominal_index'];goals=read(old/'goals.json')|read(rep/'native_goals.json')
    assert pred['source']==sha(fork/'sensors.npz')==sha(old/'sensors.npz') and pred['fresh']==sha(rep/'embedding.npz')
    for name in ('verified.json','protocol.json'):assert (fork/name).is_file()
    assert sha(rep/'sensor_only.npz')==read(rep/'choice_lock.json')['sensor_sha']
    order=[r['id'] for r in read(old/'rows.json')[60:]]+[r['id'] for r in read(rep/'sensor_rows.json')]
    assert ids==order and len(ids)==270 and len(set(ids))==270
    processed=[];truth={};paired=0;visually_distinct=0;all_strata={str(v):0 for v in TOLERANCES_MM}
    for cohort,path,skip,first in [('original',fork/'sensors.npz',60,0),('fresh',rep/'sensor_only.npz',0,180)]:
        with np.load(path) as f:
            data={k:f[k][skip:] for k in ('rgb','q','prev','ticks','instruction')}
        q=data['q'];assert q.shape[1:]==(20,8)
        for ix in range(len(q)):
            i=ix+first;j=nom[i];jx=j-first
            if i==j:continue
            a,b=ids[i],ids[j];ma,mb=meta[i],meta[j]
            assert jx>=0 and mb['mode']=='nominal' and ma['mode']!='nominal'
            assert (ma['task'],ma['initial'])==(mb['task'],mb['initial'])
            for k in ('ticks','prev','instruction'):assert np.array_equal(data[k][ix],data[k][jx]),(a,b,k)
            difference=(q[ix,:,6:8].astype('d')-q[jx,:,6:8].astype('d'))*1000.
            assert np.isfinite(difference).all()
            mx=float(np.max(np.abs(difference)));rms=float(np.sqrt(np.mean(difference**2)))
            for t in TOLERANCES_MM:all_strata[str(t)]+=int(mx<=t)
            vis=np.abs(data['rgb'][ix].astype('i2')-data['rgb'][jx].astype('i2'))
            n_changed=int((vis.reshape(20,-1).max(1)>0).sum())
            paired+=1;visually_distinct+=int(n_changed>0)
            u=lambda id:goals[id]['decision']-goals[id]['carry']
            if u(a)*u(b)!=-1:continue
            tick=int(data['ticks'][ix,-1])
            for which in (a,b):
                if which not in truth:truth[which]=native_label(h,cohort,which,tick)
            processed.append(dict(cohort=cohort,intervention_id=a,nominal_id=b,init=int(ma['initial']),mode=ma['mode'],
               task_id=ma['task'],instruction=str(data['instruction'][ix]),decision_tick=tick,returns=[goals[b],goals[a]],
               twenty_tick_max_absolute_mm=mx,twenty_tick_rms_mm=rms,
               twenty_tick_max_mm_by_joint=np.abs(difference).max(0).tolist(),twenty_tick_rms_by_joint_mm=np.sqrt((difference**2).mean(0)).tolist(),
               decision_delta_joint_mm=difference[-1].tolist(),decision_aperture_difference_mm=float((np.abs(q[ix,-1,6:]).sum()-np.abs(q[jx,-1,6:]).sum())*1000),
               signed_difference_by_tick_and_joint_mm=difference.round(7).tolist(),exterior_changed_frames=n_changed,
               mean_absolute_exterior_pixel_difference_0_255=float(vis.mean()),fraction_changed_exterior_rgb_values=float((vis>0).mean()),
               nominal_physical=truth[b],intervention_physical=truth[a],opposite_bilateral_grasp=truth[a]['bilateral']!=truth[b]['bilateral'],opposite_held_25mm=truth[a]['held_25mm']!=truth[b]['held_25mm']))
    assert len(processed)==28 and paired==216
    groups={k:scope([r for r in processed if k=='all' or r['cohort']==k]) for k in ('all','original','fresh')}
    one=groups['all']['thresholds_mm']['1.0'];supported=one['pairs']>=12 and one['distinct_nominal_layouts']>=6 and one['distinct_instruction_names']>=4
    result=dict(scope='Exploratory observational support audit. The same instruction, official initialization, 20 elapsed ticks and all 140 recorded previous command values match exactly. Each pair reverses both measured native outcomes. Several perturbations can share a nominal trajectory; counts include unique nominal layouts and instructions. A changed pixel establishes only numerical image variation. Acquisition is separately labeled by native bilateral named grasp, and by that grasp plus 25 mm target rise.',
       units='The tensor stores raw robot0_gripper_qpos as its final two fields. Robosuite single_arm.py reads self.sim.data.qpos at the two gripper joint indices. The actual default PandaGripper XML defines finger_joint1 and finger_joint2 as prismatic slides in metres, with opposite signed 0 to 0.04 and -0.04 to 0 ranges. We subtract corresponding signed coordinates between siblings before multiplying by 1000. The maximum is over all 40 coordinate/time differences; aperture and individual fingers are reported separately.',
       unit_source_sha256={'robosuite/models/assets/grippers/panda_gripper.xml':'d9d68123909d6910488310d0fae4e358ed4ac831c6d0957f3e30893a5412baac','robosuite/robots/single_arm.py':'38237d7b68c876b413f0df811b135ca3b2fb91061c011696baab07db5e87fa14'},
       sources={str(p.relative_to(h)):sha(p) for p in (fork/'predictions.json',fork/'sensors.npz',old/'rows.json',old/'goals.json',rep/'sensor_rows.json',rep/'sensor_only.npz',rep/'native_goals.json')},
       parent_scope=dict(all_perturbed_versus_nominal=paired,changed_exterior_sequences=visually_distinct,all_216_near_match_counts=all_strata),
       wrist_score_eligibility=dict(predeclared_rule=WRIST_GATE,sufficient=supported),groups=groups,pairs=processed)
    p=fork/'finger_history_overlap.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(p)
    print(json.dumps(dict(path=str(p),all=groups['all'],wrist_score_eligible=supported),indent=2,allow_nan=False))
if __name__=='__main__':run(Path(sys.argv[1]))
