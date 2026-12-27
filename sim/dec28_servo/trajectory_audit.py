"""Independent trajectory-level audits, physical progress, and the value of actually reobserving."""
from pathlib import Path
from collections import defaultdict
import json,sys
import numpy as np
from protocol import ARMS,FAMILIES,save


def main(root):
    precision=lambda q:np.abs(q[...,6]-q[...,7]);files=sorted((root/'native').glob('*.npz'));moments=defaultdict(list);comparison=defaultdict(list);task_flags=[]
    pos=[];jaw=[];rows=0;shared_ticks=0;shared_q_mismatch_ticks=0;largest_shared_q_delta=0.
    for file in files:
        with np.load(file) as f:
            p=f['q'];target=f['goal_q'][:,-1];q0=f['q0'];commands=f['actions'];n,a,t,_=p.shape;assert t==16 and a==len(ARMS)
            trajectory=np.concatenate([np.broadcast_to(q0,(n,a,1,8)),p[:,:,3::4]],axis=2)
            ee=np.linalg.norm(trajectory[:,:,:,:3]-target[:,None,None,:3],axis=-1)*1000
            ga=np.abs(precision(trajectory)-precision(target)[:,None,None])*1000
            close=(ee<=5)&(ga<=5);pos.extend(ee[:,0,0]);jaw.extend(ga[:,0,0]);rows+=n
            prefixes={}
            for i in range(n):
                for j in range(a):
                    for t in range(1,5):
                        cmd=tuple(commands[i,j,:t]);qs=p[i,j,4*t-4:4*t]
                        if cmd not in prefixes:prefixes[cmd]=qs.copy();continue
                        diff=np.max(np.abs(qs-prefixes[cmd]),axis=1);shared_ticks+=4
                        shared_q_mismatch_ticks+=int((diff>0).sum());largest_shared_q_delta=max(largest_shared_q_delta,float(diff.max()))
            for j,arm in enumerate(ARMS):
                moments[arm].append(np.stack([ee[:,j],ga[:,j],close[:,j]],axis=1))
            for a,b in [('raw_metric','raw_euclidean'),('raw_metric','raw_direct'),('raw_metric','raw_openloop'),('straight_metric','straight_euclidean')]:
                ia,ib=ARMS.index(a),ARMS.index(b);match=commands[:,ia]==commands[:,ib]
                for i in range(n):
                    first=int(np.where(~match[i])[0][0]) if not match[i].all() else 4
                    assert np.array_equal(trajectory[i,ia,:first+1],trajectory[i,ib,:first+1]),'Actuator state differs before policies choose different actions'
                    if b=='raw_openloop':assert first>=1
                    comparison[a+'_vs_'+b].append([first,int(close[i,ia,-1]),int(close[i,ib,-1])])
            flags=f['native_task_done'];task_flags.append(flags.any(axis=-1))
    summary={}
    for arm,buf in moments.items():
        x=np.concatenate(buf,axis=0);m=x[:,:2].mean(0);summary[arm]=dict(ee_mm=m[0].tolist(),jaw_mm=m[1].tolist(),both_within_5mm=x[:,2].sum(0).astype(int).tolist(),
                     strictly_reduces_ee_to_goal=((x[:,0,1:]-x[:,0,:-1])<-.001).sum(0).tolist(),strictly_reduces_jaw_to_goal=((x[:,1,1:]-x[:,1,:-1])<-.001).sum(0).tolist())
    pairs={}
    for name,vals in comparison.items():
        a=np.array(vals);pairs[name]=dict(first_command_difference_at_opportunity=[int((a[:,0]==i).sum()) for i in range(4)],identical_all_four=int((a[:,0]==4).sum()),
                                      first_only=int(((a[:,1]==1)&(a[:,2]==0)).sum()),second_only=int(((a[:,1]==0)&(a[:,2]==1)).sum()),
                                      different_sequence_success_difference=int((a[a[:,0]!=4,1]-a[a[:,0]!=4,2]).sum()))
    if (root/'scores.json').exists():
        other=json.loads((root/'scores.json').read_text());assert other['audit']['requests']==rows
        for arm,s in summary.items():assert int(other['arms']['all'][arm]['hit']['sum'])==s['both_within_5mm'][-1]
    save(root/'trajectory_audit.json',dict(goals=rows,native_groups=len(files),ticks=[0,4,8,12,16],start_ee_quantiles_mm=np.quantile(pos,[0,.1,.25,.5,.75,.9,1]).tolist(),
             start_jaw_quantiles_mm=np.quantile(jaw,[0,.1,.25,.5,.75,.9,1]).tolist(),measured_progress=summary,matched_command_prefixes=pairs,
             exact_physical_tick_comparisons=shared_ticks,nonidentical_full_rate_ticks=shared_q_mismatch_ticks,maximum_full_rate_state_diff=largest_shared_q_delta,
             original_LIBERO_task_satisfied_during_servo_by_arm=dict(zip(ARMS,np.concatenate(task_flags).sum(0).astype(int).tolist())),
             scope='Mechanism diagnostics on the original sealed endpoints. Physical-state identity before the first differing action is true for each pair, including the calibrated versus initial-plan control. Earlier success followed by divergence can reveal overshooting; all policies get exactly four opportunities.'))


if __name__=='__main__':main(Path(sys.argv[1]))
