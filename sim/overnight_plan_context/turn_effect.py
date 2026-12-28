"""Same-actor physical consequences of directional timing, with event support counts."""
from collections import defaultdict
import json,sys
from pathlib import Path
import numpy as np
import torch
from plan_register import SEEDS,save,sha

def probability(metric,bias,gain):
    return 1/(1+np.exp(-np.clip(bias+gain*(metric-.5),-40,40)))

def effect(root):
    protocol=json.loads((root/'protocol.json').read_text());rows=[];diffs=[]
    for seed in SEEDS:
        weight=root/'models'/f'visible_signed_{seed}.pt'
        state=torch.load(weight,map_location='cpu',weights_only=True)['state']
        bias=float(state['cut_bias']);gain=float(torch.nn.functional.softplus(state['cut_gain']))
        for case in protocol['cases']:
            name=f"{case['suite']}_t{case['task']:02}_i{case['init']:02}.npz"
            source=root/'native'/f'visible_signed_{seed}_learned'/name
            other=root/'native'/f'visible_signed_{seed}_no_alignment'/name
            with np.load(source) as x,np.load(other) as y:
                assert np.array_equal(x['start'],y['start'])
                optional=x['active_age']<10
                bend=x['turn'][optional];quadrature=x['alignment_removed'][optional];resid=x['expected_residual'][optional]
                e_norm=2*np.sqrt(np.maximum(quadrature**2-bend**2,0))
                k_norm=2*bend
                inner=2*(quadrature**2-resid**2)
                cos=np.divide(inner,e_norm*k_norm,out=np.zeros_like(inner),where=e_norm*k_norm>1.e-8).clip(-1,1)
                p=x['hazard'][optional];u=x['uniform'][optional];abl=probability(quadrature,bias,gain)
                # Small differences are possible because the executable computed sigmoid in its autocast context.
                error=np.max(np.abs(p-probability(resid,bias,gain))) if len(p) else 0.
                row=dict(**case,seed=seed,eligible=len(p),changed_same_history=int(np.sum((u<p)!=(u<abl))),
                         source_switch=float(p.mean()) if len(p) else None,
                         ablated_switch=float(abl.mean()) if len(p) else None,
                         expected_norm=float(e_norm.mean()) if len(p) else None,realized_norm=float(k_norm.mean()) if len(p) else None,
                         cosine=float(cos.mean()) if len(p) else None,probability_reconstruction_max_abs=float(error),
                         prediction_improvement_over_zero=float(1-np.mean(resid**2)/max(1.e-12,np.mean(bend**2))) if len(p) else None,
                         native_solved=int(x['success']),ablated_solved=int(y['success']))
                rows.append(row)
                nx,ny=int(x['steps']),int(y['steps']);n=min(nx,ny)
                cuts=sorted(t for t in set(x['launch'].tolist())^set(y['launch'].tolist()) if t<n)
                data=dict(**case,seed=seed,first_disagreement=cuts[0] if cuts else None,after={})
                if cuts:
                    t=cuts[0]
                    data['prefix_applied_commands_identical']=bool(np.array_equal(x['a'][:t],y['a'][:t]))
                    data['prefix_q_max_abs']=float(np.abs(x['q'][:t+1]-y['q'][:t+1]).max())
                    for k in (1,4,8,24,60):
                        if t+k>=n:continue
                        a,b=x['q'][t+k],y['q'][t+k]
                        data['after'][str(k)]=dict(hand_mm=float(1000*np.linalg.norm(a[:3]-b[:3])),
                          aperture_mm=float(1000*abs(abs(a[6]-a[7])-abs(b[6]-b[7]))),
                          action_rms=float(np.sqrt(np.mean((x['a'][t:t+k]-y['a'][t:t+k])**2))),
                          gripper_disagreed=bool(np.any(x['a'][t:t+k,6]!=y['a'][t:t+k,6])))
                diffs.append(data)
    panels={}
    for part,allowed in [('all',lambda s:True),('familiar',lambda s:s!='10'),('unseen',lambda s:s=='10')]:
        sel=[r for r in rows if allowed(r['suite'])];d=[r for r in diffs if allowed(r['suite']) and r['first_disagreement'] is not None]
        task=defaultdict(list)
        for r in sel:
            if r['eligible']:task[(r['suite'],r['task'])].append([r['expected_norm'],r['realized_norm'],r['cosine'],r['changed_same_history']/r['eligible'],r['prediction_improvement_over_zero']])
        v=np.array([np.mean(a,0) for a in task.values()]);idx=np.random.default_rng(2744).integers(len(v),size=(5000,len(v)))
        panel=dict(episodes=len(sel),changed_schedules=len(d),optional_opportunities=sum(r['eligible'] for r in sel),
                   directional_disagreements_on_signed_policy_states=sum(r['changed_same_history'] for r in sel),
                   endpoint_probability_reconstruction_max_abs=max(r['probability_reconstruction_max_abs'] for r in sel),
                   task_mean=v.mean(0).tolist(),task_interval=np.quantile(v[idx].mean(1),[.025,.975],axis=0).tolist(),
                   identical_command_prefix=sum(r['prefix_applied_commands_identical'] for r in d),prefix_q_max_abs=max((r['prefix_q_max_abs'] for r in d),default=0),after={})
        for k in (1,4,8,24,60):
            aa=[r['after'][str(k)] for r in d if str(k) in r['after']]
            if aa:panel['after'][str(k)]=dict(n=len(aa),median_hand_mm=float(np.median([r['hand_mm'] for r in aa])),median_aperture_mm=float(np.median([r['aperture_mm'] for r in aa])),gripper_disagreed=sum(r['gripper_disagreed'] for r in aa))
        panels[part]=panel
    save(root/'directional_mechanism.json',dict(code=sha(Path(__file__)),columns=['expected turn norm','observed turn norm','mean cosine','per-episode optional decision-change fraction','signed turn prediction relative squared-error improvement over zero'],panels=panels,states=rows,pairs=diffs))
if __name__=='__main__':effect(Path(sys.argv[1]))

