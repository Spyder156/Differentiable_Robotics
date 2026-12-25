"""Replay matched weights with an independent, validation-sampled duration profile."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from analytic_clock import from_actions
from anchor import BASE,components
from multichunk import Mixer
from offline import hard
from train import read_episodes,segment_costs
from summary import model_summary,difference


def inputs(rows,model):
    z,q,a=[pad_sequence([r[k] for r in rows],batch_first=True) for k in ('z','q','a')];v=pad_sequence([r['inertia'] for r in rows],batch_first=True) if model.inertia_dim else None
    h,_=model.sequence(z,q,F.pad(a[:,:-1],(0,0,1,0)),inertia=v)
    return z,a,h,model.scores(h,'geometry').cpu().numpy()


def donor(rows,bank,T,seed,repeat):
    cuts=np.zeros((len(rows),T),bool)
    for i,r in enumerate(rows):
        rng=np.random.default_rng(712331+4099*seed+997*repeat+11*r['id'])
        for block in range(0,T,40):
            profile=bank[rng.integers(len(bank))];starts=block+profile;cuts[i,starts[starts<T]]=True
    return cuts


@torch.inference_mode()
def main(root):
    meta=json.loads((root/'cache/manifest.json').read_text())['splits'];pol,dec=components('cuda');norm={k:torch.as_tensor(v,device='cuda') for k,v in dict(np.load(BASE/'norm.npz')).items()};out=root/'ablations/profile_placebo';out.mkdir(exist_ok=True,parents=True);summary={}
    for family in ('models','inertia_models'):
        val,unseen=[read_episodes(root/'cache',meta[s],family=='inertia_models',min_length=1) for s in ('validation','unseen')]
        for credit in (True,False):
            stages=[];label='credit' if credit else 'blocked'
            for seed in (11,22,33):
                path=out/f'{family}_{label}_s{seed}.json'
                if path.exists():stages.append(json.loads(path.read_text())['episodes']);continue
                ckpath=root/family/f'geometry_s{seed}.pt' if credit else root/'ablations'/family/f'detached_s{seed}.pt';ck=torch.load(ckpath,map_location='cuda',weights_only=True);m=Mixer(ck.get('inertia_dim',0)).cuda().eval();m.load_state_dict(ck['model']);bias=ck['threshold'];bank=[];records=[]
                for i in range(0,len(val),10):
                    rr=val[i:i+10];_,_,_,score=inputs(rr,m);cuts=hard(score,'geometry',bias,'quota40')
                    for j,r in enumerate(rr):
                        for t in range(0,len(r['a'])-39,40):
                            block=np.flatnonzero(cuts[j,t:t+40]);assert len(block)==4 and block[0]==0;bank.append(block)
                bank=np.stack(bank);rng=np.random.default_rng(1)
                for i in range(0,len(unseen),6):
                    rr=unseen[i:i+6];z,a,h,score=inputs(rr,m);T=a.shape[1];allcuts={'own':hard(score,'geometry',bias,'quota40'),'fixed10':hard(score,'fixed',0,'fixed10'),'gripper_analytic':from_actions(a[:,:,6].cpu().numpy())}
                    allcuts.update({f'donor{k}':donor(rr,bank,T,seed,k) for k in range(3)})
                    entries=[dict(episode=r['id'],task=r['task'],frames=len(r['a']),arms={}) for r in rr]
                    for k,cut in allcuts.items():
                        error,_=segment_costs(m,pol,dec,rr,[0]*len(rr),z,h,a,cut,1,norm,rng,False);errors=error.cpu().numpy()
                        for j,r in enumerate(entries):
                            n=r['frames'];idx=np.flatnonzero(cut[j,:n]);r['arms'][k]=dict(mae=float(errors[j,:n].mean()),calls=len(idx),durations=np.diff(np.r_[idx,n]).tolist())
                    records.extend(entries)
                path.write_text(json.dumps(dict(episodes=records,validation_profile_blocks=len(bank),source_policy_sha=__import__('hashlib').sha256(ckpath.read_bytes()).hexdigest())));stages.append(records);print('profile',family,label,seed,flush=True)
            key=family+'_'+label;stats={k:model_summary(stages,k) for k in ('own','fixed10','gripper_analytic','donor0','donor1','donor2')};ds=[stats[f'donor{k}'] for k in range(3)]
            placebo=dict(ds[0]);placebo['task_mae']=np.mean([v['task_mae'] for v in ds],axis=0).tolist();placebo['action_mae']=float(np.mean([v['action_mae'] for v in ds]));placebo['mean_calls_per100']=float(np.mean([v['mean_calls_per100'] for v in ds]));stats['donor_mean']=placebo
            summary[key]=dict(stats=stats,own_minus_donor=difference(stats['own'],placebo),own_minus_fixed=difference(stats['own'],stats['fixed10']),own_minus_analytic=difference(stats['own'],stats['gripper_analytic']))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base)
