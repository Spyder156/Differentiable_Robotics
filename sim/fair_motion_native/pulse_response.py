"""Separate the earliest visual response to opposite physical pulses from a changed query."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit import write


FIRST = 23


def first_tick(mask, start=0):
    ticks = np.flatnonzero(mask[start:])
    return int(ticks[0]) + start if len(ticks) else None


def changes(a, b):
    assert a.shape == b.shape
    return (a != b).reshape(len(a), -1).any(axis=1)


def measure(positive, negative):
    with np.load(positive) as a, np.load(negative) as b:
        assert float(a['dy']) > 0 and np.isclose(float(a['dy']), -float(b['dy']))
        assert str(a['task_name']) == str(b['task_name']) and int(a['init']) == int(b['init'])
        n = min(int(a['steps']), int(b['steps']))
        assert n > FIRST
        row = dict(task=str(a['task_name']), init=int(a['init']), tag=str(a['tag']),
                   case=positive.stem.rsplit('_', 1)[0], target=json.loads(str(a['shift']))['target'],
                   positive=positive.name, negative=negative.name, common_ticks=n,
                   official=[bool(a['success']), bool(b['success'])],
                   initial_signature_equal=np.array_equal(a['start'], b['start']))
        masks = {}
        for key in ('img', 'wrist_img', 'q', 'prev', 'a', 'front_tokens', 'wrist_tokens', 'state'):
            masks[key] = changes(a[key][:n], b[key][:n])
        row['pre_pulse_agreement'] = {k: not bool(v[:FIRST].any()) for k, v in masks.items()}
        row['first_difference'] = {k: first_tick(v) for k, v in masks.items()}
        queries = [np.isin(np.arange(n), tape['launch']) for tape in (a, b)]
        diff = queries[0] != queries[1]
        row['pre_pulse_agreement']['query'] = not bool(diff[:FIRST].any())
        row['all_consumed_prefix_equal'] = row['initial_signature_equal'] and all(row['pre_pulse_agreement'].values())
        row['first_different_query'] = first_tick(diff)
        row['first_shared_query_after_pulse'] = first_tick(queries[0] & queries[1], FIRST)
        a0, b0 = a['a'][:n], b['a'][:n]
        row['first_arm_difference_over_1e_minus4'] = first_tick((abs(a0[:, :6] - b0[:, :6]) > 1e-4).any(axis=1))
        row['first_jaw_difference'] = first_tick(a0[:, 6] != b0[:, 6])
        sa, sb = a['scores'][:n], b['scores'][:n]
        candidate = np.isfinite(sa) & np.isfinite(sb)
        first_candidate = first_tick(candidate, FIRST)
        row['first_shared_candidate'] = first_candidate
        row['first_candidate_scores'] = None
        if first_candidate is not None:
            row['first_candidate_scores'] = [float(sa[first_candidate]), float(sb[first_candidate])]
        return row


def describe(rows):
    strict = [r for r in rows if r['all_consumed_prefix_equal']]
    changed = [r for r in strict if r['first_different_query'] is not None]
    def median(values):
        return float(np.median(values)) if values else None
    def before_motor(r):
        t = r['first_different_query']
        return t is not None and (r['first_difference']['a'] is None or t <= r['first_difference']['a'])
    candidates = [r for r in strict if r['first_shared_candidate'] is not None]
    return dict(paired_pulses=len(rows),strict=len(strict),strict_cases_and_seeds=[r['tag']+'/'+r['case'] for r in strict],
                immediate_changed_camera=sum(r['first_difference']['img']==FIRST or r['first_difference']['wrist_img']==FIRST for r in strict),
                immediate_changed_state=sum(r['first_difference']['state']==FIRST for r in strict),
                immediate_changed_query=sum(r['first_different_query']==FIRST for r in strict),
                eligible_in_both_on_first_observation=sum(r['first_shared_candidate']==FIRST for r in strict),
                at_least_one_shared_candidate=len(candidates),
                different_query_on_first_shared_candidate=sum(r['first_different_query']==r['first_shared_candidate'] for r in candidates),
                different_query_within_five_observations=sum(FIRST<=r['first_different_query']<FIRST+5 for r in changed),
                different_query_in_common_time=len(changed),query_at_or_before_first_action_divergence=sum(map(before_motor,strict)),
                median_ticks_to_first_different_query_among_changed=median([r['first_different_query']-FIRST for r in changed]),
                median_abs_first_shared_score_difference=median([abs(r['first_candidate_scores'][0]-r['first_candidate_scores'][1]) for r in candidates]),
                any_different_action=sum(r['first_difference']['a'] is not None for r in strict),
                different_official_outcome=sum(r['official'][0]!=r['official'][1] for r in strict))


def run(root, full=False):
    cohorts={}
    for stage in sorted(root.glob('**/stress/*')):
        trials=stage/'trials'
        if not trials.is_dir():
            continue
        groups=defaultdict(list)
        for positive in sorted(trials.glob('*_live/*_ypos.npz')):
            negative=positive.with_name(positive.name.replace('_ypos.npz','_yneg.npz'))
            if not negative.is_file():
                continue
            file=stage/'pulse_response_pairs'/positive.parent.name/(positive.stem+'.json')
            row=json.loads(file.read_text()) if file.exists() and not full else {}
            if 'query' not in row.get('pre_pulse_agreement',{}):
                row=measure(positive,negative)
                write(file,row)
            mode=row['tag'].rsplit('_',2)[0]
            groups[mode].append(row)
        if groups:
            cohorts[str(stage.relative_to(root))]={mode:dict(all_fits=describe(rows),per_fit={
                tag:describe([r for r in rows if r['tag']==tag]) for tag in sorted({r['tag'] for r in rows})},rows=rows)
                for mode,rows in groups.items()}
    write(root/'physical_pulse_response.json',dict(
        interpretation='Post-hoc. Each pair has one layout, instruction, actor and training seed under opposing 30 mm target shifts after command 22. Tick 23 is the first possible response. Launch times compare actual planner invocations. The action-divergence count includes pairs whose commands first differ precisely on the first differing query. Once freshly generated commands differ, later choices can also reflect their downstream effects. The 96-D state comparison uses archived FP16. Each fit and physical start contributes one positive/negative pair.',
        cohorts=cohorts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('native',type=Path)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    run(a.native,a.full)
