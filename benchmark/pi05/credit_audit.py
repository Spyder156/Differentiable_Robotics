"""Independently combine complete new source-credit and imitation motor receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from eligibility import resolve


def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def source_exposure(folder, receipt, train_tasks, normalization):
    """Count unique expert controls, preserving overlap between paired forecasts."""
    steps = {}
    for journal in sorted(folder.glob('run_*.jsonl')):
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            step = int(row['step'])
            if step > receipt['updates']:
                continue
            inputs = (row['source'], row['rng_key'])
            previous = steps.setdefault(step, inputs)
            assert previous == inputs
    if len(steps) != receipt['updates']:
        return None
    draws = rng = bytes(32)
    windows, controls, episodes = set(), set(), set()
    for step in range(1, len(steps) + 1):
        source, key = steps[step]
        draws = hashlib.sha256(draws + np.asarray(source,'int32').tobytes()).digest()
        rng = hashlib.sha256(rng + np.asarray(key,'uint32').tobytes()).digest()
        for episode, origin, age in source:
            assert episode in train_tasks and 2 <= age <= 8
            episodes.add(episode)
            for start in (origin, origin+age):
                windows.add((episode,start))
                controls.update((episode,t) for t in range(start,start+10))
    assert draws.hex() == receipt['draw_digest'] and rng.hex() == receipt['noise_key_digest']
    return dict(unique_episodes=len(episodes),registered_episodes=normalization['train_episodes'],
                unique_tasks=len({train_tasks[e] for e in episodes}),unique_action_windows=len(windows),
                action_window_presentations=receipt['actual_origin_and_arrival_examples'],
                unique_expert_control_indices=len(controls),registered_training_controls=normalization['training_frames'],
                control_target_presentations=10*receipt['actual_origin_and_arrival_examples'])


def audit(root):
    out={'supervised':{},'paired_source':{},'return_updates':{}}
    by_case={};held={r['id'] for r in read(root/'registry/held.json')['cases']}
    train_tasks={r['id']:r['task'] for r in read(root/'registry/episodes.json') if r['split']=='train'}
    for step in (128,512,2048):
        base={}
        for mode in ('stock','turn'):
            p=root/'outputs'/mode/f'step{step:06d}'/'receipt.json'
            if not p.is_file():continue
            r=read(p);assert r['denoising_horizon']==10 and r['full_random'] and not r['any_pretrained_weights']
            base[mode]=r
            group=out['supervised'][f'{mode}_{step}']=dict(parameters=r['parameters'],updates=r['updates'],examples=r['actual_origin_and_arrival_examples'],
                 synchronized_gpu_seconds=r['train_gpu_seconds'],trunk_init_sha=r['trunk_init_sha'],step_receipt_sha=digest(p),
                 validation_flow_mean=float(np.mean([x['flow_mse'] for x in r['heldout_demo_validation']])),
                 gradient_norms=dict(zip(r['measurement_columns'][5:],r['last_update']['metrics'][5:])))
            group['source_exposure']=source_exposure(p.parent.parent,r,train_tasks,read(root/'outputs/norm.json'))
            action_file=p.with_name('expert_actions.json')
            if action_file.exists():
                a=read(action_file)
                group['source_validation_actions']={k:a[k] for k in ('episodes','real_controls','arm_mae','jaw_correct','scope')}
        if len(base)==2:
            for k in ('draw_digest','noise_key_digest','source_tensor_digest','real_flow_noise_time_digest','trunk_init_sha','source_norm_sha'):
                assert base['stock'][k]==base['turn'][k]
            shared=base['stock']['leaves'];other=base['turn']['leaves']
            assert all(other[k]['sha256']==x['sha256'] for k,x in shared.items())
        for arm in ('native_return','geometry_return','geometry_attention'):
            folder=root/'return_evidence'/arm/f'step{step:06d}'
            if not (folder/'verified.json').is_file():continue
            record=read(folder/'verified.json');sets=[]
            for batch,u in enumerate(record['updates']):
                enrolled=read(root/'return_evidence/source_plan.json')[str(step)][batch]
                retained,mask_sha=resolve(root,step,batch,enrolled)
                assert len(u['source_cases'])==len(u['episode_rewards'])==u['episodes']==len(retained)
                assert [c['id'] for c in retained]==u['source_cases']
                if mask_sha:assert u.get('common_mask_sha256')==mask_sha
                assert not set(u['source_cases'])&held
                assert u['per_event_coefficient_absolute']==1/2000 and not u['duration_multiplier']
                assert u['motor_parameters_updated']==0 and u['before']!=u['after']
                assert u['max_replayed_gaussian_logp_error']<.004 and u['max_replayed_bernoulli_logp_error']<.004
                if batch:
                    assert record['updates'][batch-1]['after']==u['before']
                cases=[];phase_counts=np.zeros(10,dtype=np.int64);complete_blocks=0;tail_calls=0;compacts=0
                for case,sgn in zip(u['source_cases'],u['episode_rewards']):
                    p=folder/f'batch{batch}'/(case+'.json')
                    if not p.exists():continue
                    c=read(p);assert c['behavior']==u['before'] and bool(c['official_flags']) and bool(c['goal'])==all(c['official_flags'])
                    assert (1 if c['goal'] else -1)==sgn
                    raw=folder/f'batch{batch}'/(case+'.summary.npz')
                    if raw.exists():
                        assert digest(raw)==c['compact_sha256']
                        with np.load(raw,allow_pickle=False) as d:
                            assert d['played_controls_per_chunk'].sum()==c['steps'] and len(d['open'])==c['draws']
                            assert np.all(d['played_controls_per_chunk']>=1) and np.max(d['played_controls_per_chunk'])<=10
                            np.testing.assert_allclose(d['chunk_logp'].sum(),d['logp_noise'].sum(dtype=np.float64)+d['logp_choice'].sum(dtype=np.float64),atol=1.e-6)
                            np.testing.assert_allclose(-sgn*d['chunk_logp'].sum()/100,c['whole_episode_score_loss'],atol=1.e-6)
                            starts=d['open']
                            final_block_start=10*(c['steps']//10)
                            second=starts[(starts%10>0) & (starts<final_block_start)]%10
                            assert len(second)==c['steps']//10
                            phase_counts+=np.bincount(second,minlength=10)
                            complete_blocks+=len(second)
                            tail_calls+=int(np.sum(starts>=final_block_start))
                            compacts+=1
                    reset=c['reset_metrics']
                    assert max(reset['pixel_max'])<=1 and reset['matched_initial_sha256']==c['initial'][0]
                    cases.append(c);by_case[step,arm,case]=c
                reset_draws=[c['reset_metrics'].get('raster_draws') or [c['reset_metrics']] for c in cases]
                sets.append(dict(batch=batch,goals=u['goals'],episodes=u['episodes'],negative=u['episodes']-u['goals'],registered=20,missing=20-u['episodes'],common_mask_sha256=mask_sha,source_batch_loss=u['batch_loss'],
                     controls=u['applied_controls'],queries=u['issued_chunks'],scored_stochastic_timing=u['timing_decisions'],
                     historical_noise_logp_max_error=u['max_replayed_gaussian_logp_error'],historical_timing_logp_max_error=u['max_replayed_bernoulli_logp_error'],
                     number_of_individually_audited_source_releases=len(cases),gradient_norms=u['gradient_norms'],
                     audited_compact_trajectories=compacts,complete_ten_control_blocks=complete_blocks,
                     second_opening_phase_counts={str(j):int(phase_counts[j]) for j in range(2,9)},
                     actual_mean_second_phase=float(phase_counts@np.arange(10)/complete_blocks) if complete_blocks else None,
                     reset_draws_in_retained_trajectory_receipts=sum(map(len,reset_draws)),
                     retained_trajectories_with_repeated_reset=sum(len(rows)>1 for rows in reset_draws),
                     largest_raw_pixel_delta_before_acceptance=max((max(row['pixel_max']) for rows in reset_draws for row in rows),default=None),
                     calls_in_final_partial_blocks=tail_calls,
                     observed_survivals_in_censored_last_chunks=sum(c['final_observed_survivals'] for c in cases),
                     sampled_noise_KL_vs_unit_Gaussian_per_open=(sum(c['mean_gaussian_kl_vs_standard']*c['draws'] for c in cases)/sum(c['draws'] for c in cases)) if cases else None,
                     separate_gradient_route_norms=u['gradient_route_norms'],actual_update_norms=u['step_norms'],
                     source_physics_seconds=u['physics_step_seconds'],source_policy_wall_seconds=u['synchronized_policy_wall_seconds'],
                     return_update_wall_seconds=u['update_wall_seconds']))
            out['return_updates'][f'{arm}_{step}']=sets
        shared_ids=sorted({cid for st,arm,cid in by_case if st==step and arm=='native_return'} &
                          {cid for st,arm,cid in by_case if st==step and arm=='geometry_return'})
        if shared_ids:
            exact=sum(by_case[step,'native_return',cid]['initial']==by_case[step,'geometry_return',cid]['initial'] for cid in shared_ids)
            raw_equal=sum(by_case[step,'native_return',cid]['reset_metrics']['raw_cameras']==by_case[step,'geometry_return',cid]['reset_metrics']['raw_cameras'] for cid in shared_ids)
            out['paired_source'][str(step)]=dict(rows=len(shared_ids),exact_physics_and_delivered_stereo=exact,
                                                  exact_raw_stereo=raw_equal,registered=40)
    target=root/'benchmark/credit_audit.json';target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    r=audit(p.parse_args().root);print('Audited supervised checkpoints',len(r['supervised']),'return tranches',len(r['return_updates']))
