"""Observed native terminal support, latent action leverage, and credit diagnostics per rung."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from score import DEFAULT,read,save
def analyze(root):
    out={}
    for step in read(root/'profiles/budgets.json')['checkpoints']:
        for arm in ('native','native_return','geometry_return'):
            rec=[read(p) for p in (root/'runs/source'/arm/str(step)).glob('*.json')]
            updates=[read(p) for p in (root/'return'/f'{arm}_{step}').glob('group_*.json')]
            if len(rec)!=40 or len(updates)!=5:continue
            rms=np.array([x['latent_action_rms'] for x in rec]);assert np.isfinite(rms).all()
            terms=[e for x in updates for e in x.get('episode_terms',[])]
            signed={}
            for sign in (-1,1):
                selected=[e for e in terms if e['coefficient']==sign]
                signed[str(sign)]=dict(episodes=len(selected),actual_chunk_terms=sum(e['openings'] for e in selected),elective_timing_terms=sum(e['hazards'] for e in selected))
            row=dict(source_complete=40,source_whole_goals=sum(x['success'] for x in rec),
                     applied_first_plan_continuous_arm_rms_quantile_0_25_50_75_100=np.quantile(rms,[0,.25,.5,.75,1]).tolist(),
                     signed_training=signed,actual_source_plans=sum(x['plans'] for x in rec),total_source_controls=sum(x['controls'] for x in rec))
            if terms:
                row.update(max_conditional_action_drift=max(x['conditional_action_drift'] for x in updates),
                           max_latent_logp_replay=max(x['latent_replay_max'] for x in terms),max_hazard_logp_replay=max(x['timing_replay_max'] for x in terms),
                           prior_weight_gradient_l2=[x['component_norms']['prior.weight'] for x in updates])
                if arm=='geometry_return':row['temporal_attention_gradient_l2']=[x['component_norms']['route_attention.in_proj_weight'] for x in updates]
            out[f'{arm}_{step}']=row
    save(root/'profiles/terminal_diagnostics.json',dict(scope='Real native source. At each reset the acquired Gaussian sample and its generating mean are decoded on the same state, before any action. RMS is over first 10 slots and six continuous arm commands; it excludes jaw and compares two actions, not two full physical outcomes.',rows=out))
if __name__=='__main__':analyze(DEFAULT)
