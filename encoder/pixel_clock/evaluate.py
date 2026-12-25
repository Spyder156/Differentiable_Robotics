"""Measure motor-cost transfer, camera sensitivity and real-time first-crossing parity."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch

from pixel_clock_model import PixelClock,Scheduler,MODES,probabilities,choice,load_heads
from train import read_data,sha,atomic


def paired(a,b,tasks):
    u=sorted(set(tasks.tolist()));means=np.array([(a-b)[tasks==j].mean() for j in u])
    res=np.random.default_rng(251225).choice(means,size=(10000,len(means)),replace=True).mean(1)
    return dict(mean=float(means.mean()),task_95=np.quantile(res,[.025,.975]).tolist(),by_task={str(t):float(m) for t,m in zip(u,means)},
                lower=int((a<b-1e-10).sum()),higher=int((a>b+1e-10).sum()),equal=int(np.isclose(a,b,rtol=0,atol=1e-10).sum()))


def donor_order(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['task']].append(i)
    placed=np.empty(len(rows),dtype=int)
    for _,items in groups.items():
        items=sorted(items,key=lambda i:(rows[i]['episode'],rows[i]['frame']))
        moves=sorted(range(1,len(items)),key=lambda k:(abs(k-len(items)/2),k))
        for shift in moves:
            donor=np.roll(items,shift)
            if all(rows[x]['episode']!=rows[y]['episode'] for x,y in zip(items,donor)):break
        else:raise ValueError('No same-task disjoint-episode donor assignment')
        placed[items]=donor
    return placed


def metrics(score,cost,ref,tasks):
    selected=choice(torch.from_numpy(score)).numpy();a=cost[np.arange(len(cost)),selected]
    return dict(cost=float(a.mean()),stopping_histogram=np.bincount(selected,minlength=5).tolist(),vs_fixed8=paired(a,ref,tasks)),selected,a


def grad_audit(net,x,z,q,prev,cost,initial):
    # Audit the motor-cost component itself, independently of warm-start and auxiliary signals.
    px=x.float().div(255).detach().requires_grad_(True);net.eval();net.rnn.train()  # cuDNN stores backward buffers in train mode; this single-layer GRU has no dropout.
    frozen=net.mode.startswith('frozen')
    net.vision.requires_grad_(not frozen)
    loss=(probabilities(net.logits(px,z,q,prev))*cost).sum(1).mean()
    knobs=[p for p in net.vision.parameters() if p.requires_grad]
    grads=torch.autograd.grad(loss,[px,*knobs])
    change=torch.stack([(v.detach().cpu()-initial[k]).square().sum() for k,v in net.vision.state_dict().items()]).sum().sqrt()
    return dict(pixel_gradient_norm=float(grads[0].norm()),pixel_abs_mean=float(grads[0].abs().mean()),motor_loss=float(loss.detach()),
                trainable_image_gradient_norm=float(torch.stack([g.square().sum() for g in grads[1:]]).sum().sqrt()) if knobs else 0.,
                image_weight_shift_from_shared_initialization=float(change),trainable_image_parameters=sum(p.numel() for p in knobs),
                frozen_image=frozen)


@torch.inference_mode()
def batch_scores(net,raw,z,q,prev,ix,donor,threshold):
    all_scores=[];other=[];prefix_error=0.
    for any_j in np.array_split(np.arange(len(ix)),max(1,len(ix)//16)):
        where=torch.tensor(any_j,device='cuda');sl=ix[where];dx=ix[donor[where]]
        v=net.vision(raw[sl]);w=net.vision(raw[dx]);ctx=(z[sl],q[sl],prev[sl]);age=torch.arange(6,10,device='cuda')
        result=net.encoded_scores(v,*ctx)[:,15+age]+.55*(age-8)-threshold
        swapped=net.encoded_scores(w,*ctx)[:,15+age]+.55*(age-8)-threshold
        singleton=[]
        for step in range(6,10):
            t=16+step
            singleton.append(net.encoded_scores(v[:,:t],*(c[:,:t] for c in ctx))[:,-1]+.55*(step-8)-threshold)
        prefix_error=max(prefix_error,float((torch.stack(singleton,-1)-result).abs().max()))
        all_scores.append(result.cpu().numpy());other.append(swapped.cpu().numpy())
    return np.concatenate(all_scores),np.concatenate(other),prefix_error


@torch.inference_mode()
def native_parity(root,raw,z,q,prev,ix,expected):
    models=load_heads(root);raw=raw[ix].cpu().numpy();out={}
    for mode,bank in models.items():
        selected=[];max_error=0.;actual_diff=[]
        for j,row in enumerate(ix):
            clock=Scheduler(mode,bank);second=10
            for pos in range(25):
                native_t=pos+1
                clock.observe_image(raw[j,pos]);cut,margin=clock.tick(native_t,z[row,pos],q[row,pos],prev[row,pos])
                phase=native_t%16
                if pos>=15 and 6<=phase<=9:
                    max_error=max(max_error,abs(float(margin)-float(expected[mode][j,phase-6])))
                    if cut:second=phase;break
            selected.append(second-6)
        exact=choice(torch.from_numpy(expected[mode])).numpy()
        out[mode]=dict(windows=len(ix),identical=int((exact==selected).sum()),max_margin_error=max_error,
                       independent_native_schedule='Tickwise PIL image ingestion, actual receiver history and first crossing of the native score on phases 6–9. No crossing selects compulsory phase 10.')
        if out[mode]['identical']!=len(ix):actual_diff=np.flatnonzero(exact!=selected).tolist()
        out[mode]['different_window_indices']=actual_diff
    return out


def run(root):
    mf=root/'models/lock.json'
    while not mf.exists():time.sleep(3)
    frozen=json.loads(mf.read_text());rows,raw,z,q,prev,act,c=read_data(root)
    if sha(root/'code/DESIGN.md')!=frozen['design'] or sha(root/'code/pixel_clock_model.py')!=frozen['model_code']:raise ValueError('Evaluation model differs from sealed control')
    ids=[i for i,row in enumerate(rows) if row['split']=='test'];tr=[rows[i] for i in ids]
    val=[i for i,r in enumerate(rows) if r['split']=='calibration'][:12];ix=torch.tensor(ids,device='cuda');donor=donor_order(tr);dr=torch.tensor(donor,device='cuda')
    if len(ix)!=200 or len({r['task'] for r in tr})!=10:raise ValueError('Expected entire held-out target')
    costs=c[ix].cpu().numpy();tasks=np.array([r['task'] for r in tr]);idx=np.arange(len(ix));ref=costs[:,2]
    dest=root/'results';dest.mkdir(exist_ok=True);report={};proof={};native_scores={};store={}
    for level in (1,4,8):
        group={};selected={};chosen_cost={};folder=root/'models'/f'L{level}';initial=torch.load(folder/'visual_source.pt',weights_only=True)
        for mode in MODES:
            score_list=[];other_list=[];seed_results={};prefix_max=0.
            for seed in (11,22,33):
                ck_path=folder/(mode+f'_s{seed}.pt')
                if sha(ck_path)!=frozen['models'][f'L{level}/'+ck_path.name]:raise ValueError('Checkpoint changed')
                ck=torch.load(ck_path,map_location='cuda',weights_only=True);net=PixelClock(mode).cuda().eval();net.load_state_dict(ck['state'])
                scores,other,error=batch_scores(net,raw,z,q,prev,ix,dr,ck['threshold']);prefix_max=max(prefix_max,error)
                sm,real,rc=metrics(scores,costs,ref,tasks);dm,swap,dc=metrics(other,costs,ref,tasks)
                seed_results[str(seed)]=dict(cost=sm['cost'],vs_fixed8=sm['vs_fixed8'],histogram=sm['stopping_histogram'],
                    donor_changed=int((real!=swap).sum()),donor_cost=dm['cost'],checkpoint_step=ck['step'],threshold=ck['threshold'])
                score_list.append(scores);other_list.append(other)
                if level==8 and seed==11:
                    native_scores[mode]=scores;proof[mode]=grad_audit(net,raw[val],z[val],q[val],prev[val],c[val],initial)
            scores=np.mean(score_list,0);other=np.mean(other_list,0);m,real,rc=metrics(scores,costs,ref,tasks);d,swap,dc=metrics(other,costs,ref,tasks)
            group[mode]=dict(**m,donor_cost=d['cost'],donor_changed=int(np.sum(real!=swap)),changed_fraction=float(np.mean(real!=swap)),
                donor_score_mean_absolute_change=float(np.abs(scores-other).mean()),real_minus_donor=paired(rc,dc,tasks),seeds=seed_results,
                batched_vs_causal_prefix_max_logit_delta=prefix_max)
            selected[mode]=real;chosen_cost[mode]=rc;store[f'L{level}_{mode}_scores']=np.stack(score_list)
            store[f'L{level}_{mode}_donor_scores']=np.stack(other_list);store[f'L{level}_{mode}_selected']=real
        comparisons={}
        for left,right in [('geometry','frozen_geometry'),('direct','frozen_direct'),('geometry','direct'),('frozen_geometry','frozen_direct')]:
            comparisons[left+'_minus_'+right]=paired(chosen_cost[left],chosen_cost[right],tasks)
        report[str(level)]=dict(arms=group,comparisons=comparisons)
    parity=native_parity(root,raw,z,q,prev,ix,native_scores)
    np.savez_compressed(dest/'window_scores.npz',name=[r['name'] for r in tr],task=tasks,cost=costs,donor=donor,**store)
    atomic(dest/'report.json',dict(registered_source=sha(root/'protocol.json'),weights=sha(mf),fixed8_cost=float(ref.mean()),oracle_cost=float(costs.min(1).mean()),
           fixed8_minus_oracle=float((ref-costs.min(1)).mean()),n=len(ix),task_count=len(set(tasks.tolist())),task_windows={str(t):int((tasks==t).sum()) for t in sorted(set(tasks.tolist()))},
           gradient_audit_on_source_calibration=proof,exact_native_prefix_parity=parity,levels=report,
           cost_definition='Normalized π0.5 action imitation error; lower is better. Motor queried on expert states with common noise, all five permitted split costs evaluated.'))
    print('results',dest/'report.json','native parity',parity,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
