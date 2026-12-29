"""Audit mechanically matched siblings before and after the independent gate lock."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


TOLERANCES = (0.1, 0.25, 0.5, 1.0, 2.0)
PRIMARY = ('linear/exterior_wrist', 'linear/fingers')
FIELDS = {'rgb', 'wrist', 'q', 'prev', 'ticks', 'id', 'decision', 'instruction'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def scope(rows):
    return dict(pairs=len(rows), layouts=len({r['group'] for r in rows}),
                tasks=len({r['task'] for r in rows}), distinct_official_init_indices=len({r['init'] for r in rows}),
                heldout_pairs=sum(r['heldout'] for r in rows))


def stats(values):
    if not len(values):
        return None
    return dict(min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)))


def collect_sensors(root):
    roster = root/'cases.jsonl'
    cases = [json.loads(line) for line in roster.read_text().splitlines()]
    assert len(cases) == len({r['id'] for r in cases}) == 90
    groups = defaultdict(dict)
    hashes = {}
    for row in cases:
        if row['split'] != 'test':
            continue
        assert row['mode'] not in groups[row['group']]
        path = root/'exposed'/(row['id']+'.npz')
        with np.load(path) as f:
            assert set(f.files) == FIELDS, f.files
            data = {key: f[key] for key in FIELDS}
        assert str(data['id']) == row['id']
        assert data['prev'].shape == (20,7) and data['q'].shape == (20,8)
        assert all(data[k].shape == (20,128,128,3) for k in ('rgb','wrist'))
        tick = int(data['decision'])
        assert tick == row['early_decision'] == row['source_close']-6
        assert np.array_equal(data['ticks'], np.arange(tick-19, tick+1))
        assert np.isfinite(data['q']).all() and np.isfinite(data['prev']).all()
        hashes[row['id']] = digest(path)
        groups[row['group']][row['mode']] = (row, data)
    assert len(groups) == 18 and len(hashes) == 54
    pairs = []
    for group, modes in sorted(groups.items()):
        assert set(modes) == {'nominal','offset_far','offset_near'}
        nominal, a = modes['nominal']
        for mode in ('offset_near','offset_far'):
            offset, b = modes[mode]
            for field in ('task_name','init','heldout','seed'):
                assert nominal[field] == offset[field]
            for field in ('ticks','prev','decision','instruction'):
                assert np.array_equal(a[field], b[field]), (group, mode, field)
            d = (b['q'][:,-2:].astype(float) - a['q'][:,-2:].astype(float))*1000
            row = dict(group=group, instruction=str(a['instruction']), task=nominal['task_name'],
                       init=nominal['init'], heldout=nominal['heldout'], mode=mode,
                       nominal=nominal['id'], offset=offset['id'], tick=int(a['decision']),
                       max_mm=float(np.max(np.abs(d))), rms_mm=float(np.sqrt(np.mean(d*d))),
                       rms_by_finger_mm=np.sqrt(np.mean(d*d, axis=0)).tolist(),
                       current_signed_mm=d[-1].tolist())
            row['hand_xyz_max_mm']=float(np.max(np.linalg.norm((b['q'][:,:3]-a['q'][:,:3]).astype(float),axis=1))*1000)
            for field in ('rgb','wrist'):
                difference = np.abs(b[field].astype('int16')-a[field].astype('int16'))
                row[field] = dict(changed_frames=int(np.any(difference,axis=(1,2,3)).sum()), mean_pixel_mae=float(difference.mean()))
            pairs.append(row)
    report=dict(scope=scope(pairs), thresholds_mm={str(t):scope([r for r in pairs if r['max_mm'] <= t]) for t in TOLERANCES},
                max_mm=stats([r['max_mm'] for r in pairs]), rms_mm=stats([r['rms_mm'] for r in pairs]),
                unit='Final two state fields are signed MuJoCo Panda finger slide qpos in metres. Each corresponding coordinate is subtracted, then scaled by 1000. Maximum spans 20 ticks × 2 coordinates. Source XML and state extractor provenance in modality_fork/finger_history_overlap.json.',
                layout_definition='Distinct native instruction and init combinations, where LIBERO defines separate physical states per task. The count of reusable integer indices alone is also shown.',
                common_commands_per_pair=140, common_ticks_per_pair=20, case_manifest_sha256=digest(roster), exposed_sha256=hashes, pairs=pairs)
    write(root/'blind_finger_support.json', report)
    return report


def ranked_scores(pairs, outputs):
    # A tie contributes half a correct rank. Show strict correct, wrong, tie and hard decisions as well.
    by_model={}
    for model in PRIMARY:
        hits=[]; hard=[]; calls=[]
        for r in pairs:
            a,b = outputs[r['nominal']], outputs[r['offset']]
            ua,ub = float(a['utilities'][model]),float(b['utilities'][model])
            assert (ua>0)==a['choices'][model] and (ub>0)==b['choices'][model]
            diff=float(r['offset_gain'])*(ub-ua)
            hits.append(.5 if diff==0 else float(diff>0))
            hard.append(int((ub>0)==(r['offset_gain']>0) and (ua>0)==(r['nominal_gain']>0)))
            calls.append(int(ua>0)+int(ub>0))
        by_model[model] = dict(correct=hits.count(1.), wrong=hits.count(0.), ties=hits.count(.5),
                               direction_score=float(np.mean(hits)), both_sign_decisions_correct=sum(hard),
                               retry_selections_counting_shared_nominals=sum(calls), pairs=len(hits))
        by_model[model]['per_task'] = {task:dict(pairs=sum(r['task']==task for r in pairs),
            direction_score=float(np.mean([v for r,v in zip(pairs,hits) if r['task']==task]))) for task in sorted({r['task'] for r in pairs})}
    return by_model


def score(root, modelroot, expected_lock_sha):
    # No target goal access occurs until all IDs, outputs, cutoff decisions and the independently announced hash pass.
    lockpath = modelroot/'decision_lock.json'
    assert digest(lockpath)==expected_lock_sha, 'Independently announced lock is required'
    predictions = modelroot/'decisions.json'
    assert read(lockpath)['decisions_sha256'] == digest(predictions)
    rows = read(predictions)['rows']
    outputs={r['id']:r for r in rows}
    assert len(rows)==len(outputs)==54
    blind=read(root/'blind_finger_support.json')
    assert set(outputs)==set(blind['exposed_sha256'])
    for key,value in blind['exposed_sha256'].items():
        assert digest(root/'exposed'/(key+'.npz'))==value
    for r in rows:
        for m in PRIMARY:
            assert np.isfinite(r['utilities'][m]) and r['choices'][m]==(r['utilities'][m]>0)
    goals=read(root/'native_goals.json')
    assert set(outputs)==set(goals)
    for g in goals.values():
        assert all(g[k] in (0,1) for k in ('carry','decision'))
    gain=lambda key:int(goals[key]['decision'])-int(goals[key]['carry'])
    pairs=blind['pairs']
    for r in pairs:
        r.update(nominal_gain=gain(r['nominal']), offset_gain=gain(r['offset']))
    reversed_pairs=[r for r in pairs if r['nominal_gain']*r['offset_gain']==-1]
    matched=[r for r in reversed_pairs if r['max_mm']<=1.0]
    support=scope(matched)
    eligible=support['pairs']>=12 and support['layouts']>=6 and support['tasks']>=4
    detail=[dict(nominal=r['nominal'],offset=r['offset'],group=r['group'],max_mm=r['max_mm'],
                 nominal_gain=r['nominal_gain'],offset_gain=r['offset_gain']) for r in matched]
    result=dict(scope='Registered held-out 54 cases; each of 36 offsets compared to its common nominal. Counts can reuse a nominal. Preference reversal requires opposite nonzero differences of true native terminal returns.',
        lock_sha256=expected_lock_sha, decisions_sha256=digest(predictions), goals_sha256=digest(root/'native_goals.json'),
        blind_audit_sha256=digest(root/'blind_finger_support.json'),
        all_siblings=scope(pairs), opposite_siblings=scope(reversed_pairs),
        native_gain_pairs=[dict(nominal_gain=a, offset_gain=b, pairs=n)
                           for (a,b),n in sorted(Counter((r['nominal_gain'],r['offset_gain']) for r in pairs).items())],
        opposite_thresholds_mm={str(t):scope([r for r in reversed_pairs if r['max_mm']<=t]) for t in TOLERANCES},
        primary_support=support, primary_threshold_mm=1., minimum=dict(pairs=12,layouts=6,tasks=4),
        eligible=eligible, scores=ranked_scores(matched,outputs) if eligible else None,
        supported_pairs=detail, opposite_max_mm=stats([r['max_mm'] for r in reversed_pairs]))
    write(root/'matched_support.json', result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--model-root',type=Path)
    p.add_argument('--released-lock-sha',help='Post-lock scoring only, after explicit independent release')
    args=p.parse_args()
    if args.released_lock_sha:
        assert args.model_root is not None
        print(json.dumps(score(args.root,args.model_root,args.released_lock_sha),indent=2))
    else:
        r=collect_sensors(args.root)
        print(json.dumps({k:r[k] for k in ('scope','thresholds_mm','max_mm','rms_mm')},indent=2))
