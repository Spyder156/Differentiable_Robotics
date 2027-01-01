"""Independent replay of actual learned edits and paired task-level native outcome summaries."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from native_archive import H,N,digest,rows,save


def compare(table,arm,ref):
    tasks=sorted({(r['suite'],r['task']) for r in table});delta=np.asarray([int(r['arms'][arm]['goal'])-int(r['arms'][ref]['goal']) for r in table]);groups=np.asarray([tasks.index((r['suite'],r['task'])) for r in table])
    sums=np.bincount(groups,weights=delta,minlength=len(tasks));sizes=np.bincount(groups,minlength=len(tasks));rng=np.random.default_rng(20270101);draw=rng.integers(len(tasks),size=(10000,len(tasks)))
    sample=sums[draw].sum(1)/sizes[draw].sum(1);return dict(paired=len(table),tasks=len(tasks),won=int((delta==1).sum()),lost=int((delta==-1).sum()),difference=float(delta.mean()),cluster_percentile_95=np.quantile(sample,[.025,.975]).tolist())


def subgroup(table):
    arms=list(table[0]['arms']);out={}
    for arm in arms:
        opts=[r['arms'][arm] for r in table];out[arm]={k:sum(int(x[k]) for x in opts) for k in ('goal','steps','pi_calls','passes','inspections','new_camera_passes','stale_camera_passes')}
    return dict(n=len(table),strict=sum(r['strict'] for r in table),reached=sum(r['reached'] for r in table),counts=out,versus_carry={a:compare(table,a,'carry') for a in arms if a!='carry'},fresh_vs_stale=compare(table,'arrival','stale') if 'stale' in arms else None)


def decoder_replay(split,table):
    import torch
    from scipy.spatial.transform import Rotation
    repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'probe'))
    from attention_motor import Refiner
    from adapter import Arrival
    torch.set_num_threads(1);parent=Refiner.load(H/'attention_motor/goal_fit/two_11.pt');editors={}
    for a in ('arrival','stale'):
        path=H/'attention_arrival/fit'/(a+'_11.pt');info=json.loads(path.with_suffix('.json').read_text());assert digest(path)==info['sha']
        ed=Arrival(parent,stale=a=='stale');ed.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));editors[a]=ed.eval(),info['alpha']
    checks=[]
    for r in table:
        if not r['strict'] or not r['reached']:continue
        cid=r['id'];expose=N/'forks'/split/'exposed'/(cid+'.npz');armdata={}
        with np.load(expose,allow_pickle=False) as x:
            t=int(x['tick']);q=x['q9'];j=4
            rel=(Rotation.from_rotvec(q[j,3:6])*Rotation.from_rotvec(q[j-1,3:6]).inv()).as_rotvec();jaw=abs(q[j,6]-q[j,7])-abs(q[j-1,6]-q[j-1,7]);launch_robot=np.r_[q[j],q[j,:3]-q[j-1,:3],rel,jaw].astype('f')
            parent.set_goal_text(str(x['instruction']));held,cache=parent.begin(x['launch_rgb'],launch_robot,x['base']);h=x['held'];h_error=float(np.abs(h-held).max());assert h_error<.0003,(cid,h_error)
            for a in ('extra_pass','arrival','stale'):
                if a not in r['arms']:continue
                if a=='extra_pass':pred=parent.finish(cache)
                else:
                    ed,alpha=editors[a];pred=ed.correct(x['launch_rgb'],x['rgb'],x['robot'],parent.goal_index,cache,h,x['applied_four'],alpha)
                with np.load(N/'raw'/split/(cid+'__'+a+'.npz')) as z:
                    i=np.where(z['plan_ticks']==t)[0].item();actual=z['plans'][i];err=float(abs(pred-actual).max());assert err<.0003,(cid,a,err)
                    consumed=min(4,int(z['steps'])-t);used=slice(4,4+consumed);armdata[a]=dict(max_plan_replay_error=err,first_four_cached_slots_max=float(abs(actual[:4]-h[:4]).max()),executed_after_edit=consumed,any_consumed_jaw_switch=bool(np.any((actual[used,6]>=0)!=(h[used,6]>=0))),mean_abs_consumed_arm_edit=float(abs(actual[used,:6]-h[used,:6]).mean()))
                    if a in ('arrival','stale'):
                        same_weights_old_images=ed.correct(x['launch_rgb'],x['launch_rgb'],x['robot'],parent.goal_index,cache,h,x['applied_four'],alpha)
                        delta=pred[used]-same_weights_old_images[used]
                        armdata[a].update(same_weights_replace_arrived_with_launch_mean_arm=float(abs(delta[:,:6]).mean()),same_weights_replace_arrived_with_launch_max=float(abs(delta).max()),same_weights_image_swap_jaw_changes=int(np.sum((pred[used,6]>=0)!=(same_weights_old_images[used,6]>=0))))
                        if a=='stale':np.testing.assert_array_equal(pred,same_weights_old_images)
            checks.append(dict(id=cid,same_launch_max_error=h_error,arms=armdata))
    save(N/'forks'/split/'decoder_replay.json',dict(n=len(checks),eligibility='All reached cases with byte-identical pre-fork state, views, applied actions and issued plans across registered arms',checks=checks))


def report(split):
    dest=N/'forks'/split;receipt=json.loads((dest/'verified.json').read_text());assert digest(dest/'rewards.json')==receipt['rewards_sha'];table=json.loads((dest/'rewards.json').read_text());spec=json.loads((N/'deployment.json').read_text());cases={c['id']:c for c in rows(spec,split)}
    subsets={'all':table,'strict_reached':[r for r in table if r['strict'] and r['reached']], 'short':[r for r in table if r['suite']!='10'],'long':[r for r in table if r['suite']=='10']}
    if split=='test':
        for sign in (-1,0,1):subsets['pulse_'+str(sign)]=[r for r in table if cases[r['id']]['perturb']==sign]
    else:
        for condition in ('clean','shift'):subsets[condition]=[r for r in table if r['condition']==condition]
    result={k:subgroup(v) for k,v in subsets.items() if v};save(dest/'outcomes_summary.json',dict(split=split,verification=digest(dest/'verified.json'),subgroups=result,uncertainty='10,000 paired bootstraps of entire named instructions, retaining all cases of each sampled instruction.'))
    decoder_replay(split,table)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('fit','validation','test'));report(p.parse_args().split)
