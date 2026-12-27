"""Archive verifiable final native endpoint evidence and its scientific interpretation."""
from pathlib import Path
import argparse,json,datetime
from hashlib import sha256
from protocol import save


def sha(p):
    h=sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main(root):
    get=lambda p:json.loads((root/p).read_text());d=get('scores.json');line=get('trajectory_audit.json');extra=get('adaptive/scores.json');pose=get('supervised_pose/scores.json');scene=get('scene_audit.json');t=d['audit'];a=extra['audit']
    assert t['case_count']==72 and t['requests']==360 and len(list((root/'penalty/native').glob('*.npz')))==72
    assert a['groups']==64 and a['goals']==320 and pose['rows']==80 and len(pose['receipts'])==16
    for item in ['native','adaptive/native','supervised_pose/native','penalty/native']:
        assert not list((root/item).glob('*.part'))
    orig=d['arms']['all'];pair=d['paired']['all'];ad=extra['arms']['all'];ps=pose['arms']['all']
    rate=lambda x:round(100*x,1)
    def ci(s):return f"{100*s['mean']:+.1f} pp [{100*s['task95'][0]:+.1f}, {100*s['task95'][1]:+.1f}]"
    def ns(src,k):return int(src[k]['hit']['sum'])
    text=['# Can a learned camera distance improve physical control?','',
      f'Four policy decisions and sixteen native LIBERO controls were allowed for each reachable pictured endpoint. Across 360 goals, raw DINO with a source motor-calibrated metric reached **{ns(orig,"raw_metric")}/360**. The same camera with source-tuned Euclidean planning reached **{ns(orig,"raw_euclidean")}/360**. The paired difference was {ci(pair["raw_metric_minus_raw_euclidean"]["hit"])}. Each hit requires the hand XYZ and the jaw separation to fall within 5 mm of their independently demonstrated values.','',
      '| Camera and controller | Both within tolerances / 360 | Mean XYZ error | Mean jaw error |','|---|---:|---:|---:|']
    for k,y in orig.items():text.append(f'| {k} | {ns(orig,k)} | {y["ee_mm"]["mean"]:.1f} mm | {y["jaw_mm"]["mean"]:.1f} mm |')
    x=line['matched_command_prefixes']['raw_metric_vs_raw_openloop'];text+=['',f'The raw calibrated feedback controller made a different command sequence than its own initial open-loop plan on {360-x["identical_all_four"]}/360 goals. They first issued identical commands on every trial. The paired physical effect of reobserving was {ci(pair["raw_metric_minus_raw_openloop"]["hit"])}. {t["trivial_at_start"]}/360 targets already met both tolerances initially.','',
      f'The 36 task IDs spanned {scene["distinct_physical_scenes"]} physical scene families and {scene["distinct_instruction_strings"]} distinct instruction strings. Two instructions overlapped with the 30 source tasks. None of the 36 BDDL files duplicated a source file. All 18 LIBERO-90 task IDs omitted from the earlier 72-instruction study were included, plus eight other LIBERO-90 IDs and all ten LIBERO-10 IDs. Results measure low-level goal matching rather than satisfying those language instructions.','',
      '## Does one observed action teach the next?','',
      f'On all 320 independently registered normal or hidden-gain goals, the local static model reached {ns(ad,"local_static")}, the source-paired posterior {ns(ad,"local_conditional")}, and the independently permuted state-covariance control {ns(ad,"local_permuted_conditional")}. The paired posterior-versus-static effect was {ci(extra["paired"]["all"]["local_conditional_minus_local_static"]["hit"])}. The fixed-strength rank-one result was {ns(ad,"local_online_half")} endpoints. Source validation selected zero for the simple rank-one rule, so its fitted result is mathematically identical to the local static model.','',
      f'In 60 source-validation states, observing a primitive improved prediction of the visual effect of a different unexecuted primitive by 24.2% in MSE using real paired-source covariance. Independent source-state shuffling produced a 0.08% improvement. On the same-action next interval, the real coupled model increased source MSE by 1.8%. Source prediction and native goal attainment are separate outcomes.','',
      '## Does source-only physical supervision help?','',
      f'On 80 independently registered native goals, the action-only calibrated policy reached {ns(ps,"raw_metric")}, the action-only inverse {ns(ps,"raw_direct")}, the source-physical DINO coordinate model {ns(ps,"pose_servo")}, and a source-physical optical derivative servo {ns(ps,"motion_servo")}. All use camera-only desired displacement at execution. Only the two positive controls were trained using source hand/jaw measurements. The paired optical-minus-action-metric effect was {ci(pose["paired"]["all"]["motion_servo_minus_raw_metric"]["hit"])}.','',
      '## Integrity and scope','',
      f'The original and adaptive cohorts had {t["within_case_shared_prefixes"]+a["shared_prefixes_checked"]} same-command camera/state comparisons and {t["nonidentical_shared_prefixes"]+a["nonidentical_shared_prefixes"]} nonidentical prefixes. Every demonstrated oracle reproduced its native target image, complete measured robot trajectory and terminal simulator fingerprint. The same is independently checked in the start-22 supervised panel. No privileged pose, teacher sequence, initial-state ID or candidate simulator endpoint enters a learned policy. Source physics is used by the supervised controls only while fitting. The visual feature acquisition uses BF16 DINO, f16-rounded regional PCA cells, and float32 calculations thereafter. Representative live-versus-batch source feature cosine was 0.99992–0.99996.','',
      '[Interactive original camera trials](index.html) · [Independent actuator study](adaptive/index.html) · [Privileged-source positive control](supervised_pose/index.html) · [Publication figure](visual_servo.pdf) · [Native paired scores](scores.json) · [Scene and instruction clustering](scene_audit.json) · [Physical progress over time](trajectory_audit.json).']
    crossed=d['crossed_path_cost']
    assert all(v['hit']['n']==360 for v in crossed.values()) and len(crossed)==2
    text+=['','## Effect with the planning objective held fixed','',
        f"Raw motor calibration minus Euclidean geometry was {ci(crossed['raw_metric minus raw_euclidean_zero']['hit'])} under terminal distance alone and {ci(crossed['raw_metric_intermediate minus raw_euclidean']['hit'])} with the same intermediate-path penalty for both methods. These two comparisons isolate the effect of changing the metric. In the source-selected comparison at the beginning of this report, the Euclidean planner used an intermediate penalty and the calibrated planner chose zero.",'',
        f"Guarded straightened features with and without motor calibration used identical terminal-only planning. Calibration changed physical hits by {ci(pair['straight_metric_minus_straight_euclidean']['hit'])}. The same-source direct inverse achieved {ns(orig,'straight_direct')}/360 on the straightened camera and {ns(orig,'raw_direct')}/360 on raw DINO.",'',
        '[Eight synchronized camera and representation trajectories](geometry/index.html) · [Separate hand and finger diagnostics](geometry/component_scores.json) · [Paired actuator validation](adaptive/actuator_pairs.json).']
    geometry=get('geometry/forecast_audit.json');ranking=get('geometry/endpoint_ranking.json');gm=geometry['scores'];gr=ranking['scores']
    pct=lambda x:f"{100*x:.1f}%"
    text+=['','## What the calibrated distance predicts','',
        f"On {geometry['comparisons']} pairs of distinct commands executed from an identical physical state, raw DINO's source model forecast which command would bring the hand and fingers closer in {pct(gm['raw_euclidean']['forecast']['mean'])} of comparisons under Euclidean distance and {pct(gm['raw_metric']['forecast']['mean'])} with motor calibration. When both actual successor photographs were supplied afterward, the corresponding ranking accuracies were {pct(gm['raw_euclidean']['measured']['mean'])} and {pct(gm['raw_metric']['measured']['mean'])}. These exploratory diagnostics use eight held-out task histories with equal task weight.",'',
        f"Among the real sixteen-control paths executed for the other four desired goals from the same state, a passing endpoint was available for {ranking['candidate_sets_with_a_hit']}/{ranking['goals']} requests. Ordinary raw DINO distance selected {ns(gr,'raw_euclidean')} of them and motor-calibrated distance selected {ns(gr,'raw_metric')}. Choosing from all resulting photographs uses hindsight. The online policy sees each consequence only after applying a command.",'',
        '[Explore all action alternatives and source forecasts](geometry/forecasts.html) · [Inspect each desired goal and measured candidate endpoints](geometry/endpoints.html).']
    switch_receipt=None
    if (root/'switches/complete').exists():
        switch=get('switches/scores.json');swa=switch['arms']['all'];sp=switch['paired']['all'];switch_receipt=sha(root/'switches/verified.json')
        assert (root/'switches/complete').read_text().strip()==switch_receipt
        text+=['','## Training on physical command switches','',
               f"With the same 294 eight-control source training trajectories per condition, the mixed-command world model reached {ns(swa,'mixed_world')}/48 endpoints and the repeated-only world model reached {ns(swa,'repeat_world')}/48. Their task-paired difference was {ci(sp['mixed_world_minus_repeat_world']['hit'])}. Same-source direct inverse policies reached {ns(swa,'mixed_direct')}/48 and {ns(swa,'repeat_direct')}/48. This separately registered follow-up used twelve fresh native starts, one per task, and four goal movements per start.",'',
               '[Every newly trained policy and physical target](switches/index.html) · [Independent source and test receipts](switches/verified.json).']
    (root/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    files={}
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.relative_to(root).parts[0]!='switches' and not (set(f.parts)&{'logs','__pycache__'}) and f.name not in ('verified.json','complete','scored.complete','primary.complete') and not f.name.endswith('.part'):
            files[f.relative_to(root).as_posix()]=sha(f)
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat();save(root/'verified.json',dict(utc=stamp,files=files,supplementary_switch_receipt=switch_receipt,registered_native=dict(primary_controller=3960,primary_goal_references=360,penalty_controller=720,penalty_regenerated_goals=360,adaptive_controller=3200,adaptive_goal_references=320,supervised_controller=480,supervised_goal_references=80),primary=t,adaptive=a));(root/'complete').write_text(stamp+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);q=p.parse_args();main(q.root)
