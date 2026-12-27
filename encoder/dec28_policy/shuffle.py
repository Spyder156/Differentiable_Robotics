"""Exact expected action cost when each episode's own learned cut phases are permuted."""
from pathlib import Path
import json
import numpy as np
import torch
from clock import Clock,decisions
from joint import System,Blocks
from train_actor import ROOT,Bank,language,atomic


def statistics(cost,choice,episode,tasks,best):
    cost=np.asarray(cost);choice=np.asarray(choice);episode=np.asarray(episode);tasks=np.asarray(tasks)
    rows=np.arange(len(cost));chosen=cost[rows,choice];shuffle=np.zeros(len(cost));by=[]
    for name in np.unique(episode):
        ids=np.flatnonzero(episode==name);freq=np.bincount(choice[ids],minlength=9)/len(ids)
        # This is the exact expectation over all within-episode permutations, preserving the entire phase multiset.
        shuffle[ids]=cost[ids]@freq
        by.append((int(tasks[ids[0]]),float((chosen[ids]-shuffle[ids]).mean())))
    by=np.array(by);rng=np.random.default_rng(17172);rep=[]
    for task in np.unique(by[:,0]):
        v=by[by[:,0]==task,1];rep.append(rng.choice(v,(2000,len(v))).mean(1))
    dist=np.mean(rep,axis=0)
    return dict(windows=len(rows),episodes=len(by),error=float(chosen.mean()),fixed10=float(cost[:,4].mean()),
        validation_best_phase=best+6,validation_best_constant=float(cost[:,best].mean()),
        exact_episode_shuffle=float(shuffle.mean()),actual_minus_shuffle=float((chosen-shuffle).mean()),
        equal_task_episode_delta=float(np.mean([by[by[:,0]==t,1].mean() for t in np.unique(by[:,0])])),episode_bootstrap_95=np.quantile(dist,[.025,.975]).tolist(),
        oracle=float(cost.min(1).mean()),phase_hist=np.bincount(choice,minlength=9).tolist())


@torch.inference_mode()
def primary(root,rep,seed,split,rows):
    pref=f'{rep}_{seed}';out=root/'shuffles';tab=torch.load(root/'table'/f'{pref}_{split}.pt',weights_only=True);starts=tab['starts'].numpy()
    lens=[]
    for r in rows:
        with np.load(root/'data/episodes'/r['file']) as x:lens.append(len(x['q']))
    group=np.searchsorted(np.cumsum(lens),starts,side='right')
    val=torch.load(root/'table'/f'{pref}_validation.pt',weights_only=True);best=int(val['cost'].mean(0).argmin())
    obs=tab['obs'].cuda();s=tab['starts'].cuda();step=torch.arange(20,device='cuda');idx=torch.arange(len(s),device='cuda')
    for kind in ('signed','direct'):
        file=out/f'primary_{pref}_{kind}.json'
        if file.is_file():continue
        ck=torch.load(root/'routers'/f'{pref}_{kind}.pt',weights_only=True);net=Clock(kind).cuda().eval();net.load_state_dict(ck['weights'])
        selection=torch.cat([decisions(net(obs[s[t,None]+step].float()),ck['threshold']) for t in idx.split(512)]).cpu().numpy()
        atomic(file,statistics(tab['cost'].numpy(),selection,group,tab['task'].numpy(),best))


@torch.inference_mode()
def joint(root,variant,seed,banks,lang):
    file=root/'shuffles'/f'joint_{variant}_{seed}.json'
    if file.is_file():return
    ck=torch.load(root/'joint'/f'{variant}_{seed}.pt',weights_only=True);net=System(variant).cuda().eval();net.load_state_dict(ck['weights'])
    results={}
    for split,bank in banks.items():
        ids=torch.arange(0,len(bank.keys),29 if split=='validation' else 37,device='cuda');cs=[];ys=[]
        for ix in ids.split(40):
            b=bank.get(ix,lang);c,z,v=net(*b);cs.append(c.cpu());ys.append(decisions(z,ck['threshold']).cpu())
        starts=bank.keys[ids];end=np.cumsum([v[1] for v in bank.b.ranges])
        results[split]=torch.cat(cs).numpy(),torch.cat(ys).numpy(),np.searchsorted(end,starts.cpu().numpy(),side='right'),bank.b.d['task'][starts].cpu().numpy()
    best=int(results['validation'][0].mean(0).argmin());atomic(file,statistics(*results['unseen'],best))


def run():
    root=ROOT;out=root/'shuffles';out.mkdir(exist_ok=True)
    spec=json.loads((root/'data/design.json').read_text())['splits'];lang=language(root)
    for rep in ('dino','predictive','straight'):
        for seed in (11,22,33):primary(root,rep,seed,'unseen',spec['unseen'])
    banks={s:Blocks(Bank(root,spec[s],'dino')) for s in ('validation','unseen')}
    for seed in (11,22,33):
        for mode in ('joint','stopped','direct'):joint(root,mode,seed,banks,lang)


if __name__=='__main__':run()
