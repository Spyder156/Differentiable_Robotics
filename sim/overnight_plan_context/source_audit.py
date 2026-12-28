"""A separate source-validation intervention that preserves factual motor proposals."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from context import ContextActor,source_forward
from fit import aligned
from data import Bank
from joint import CANDIDATES,distribution,ordered_cost
from plan_register import ARMS,SEEDS,save,sha

def register(root):
    p=root/'source/plan_swap_protocol.json'
    cfg=dict(scope="Supplement registered after main protocol and before any fitted context weight or test outcome. Existing validation episodes only. All native and training decisions remain as originally registered.",
             source=sha(root/'protocol.json'),code=sha(Path(__file__)),
             cohorts="Every valid validation block at tick 0 modulo 12, every third eligible block per episode. Donor sampled deterministically from a distinct validation episode of the same instruction and the same elapsed episode-fraction quartile. Every known age/duration remains identical. Report omitted anchors without such a donor.",
             interventions="Keep measured images/pose, previous actual commands, instruction, age and original motor proposals fixed. Replace only the held-plan input to the score with the same actor's generated donor plan, or reverse the remaining commands. Recompute seven-frame prior-only prediction and current full-space turn. Compare exact expected imitation error using factual candidate costs. Members of the blind arm should be exactly invariant.")
    if p.exists():assert json.loads(p.read_text())==cfg
    else:save(p,cfg)

@torch.no_grad()
def score(root):
    spec=json.loads((root/'source/plan_swap_protocol.json').read_text());assert spec['code']==sha(Path(__file__))
    bank=Bank(root,('train','validation'));d=bank.fields;eligible=aligned(bank,'validation')
    # Restrict within each episode before sampling. No source or native labels enter matching.
    use=((eligible-d['begin'][eligible])%36==0);start=eligible[use]
    e=d['begin'][start].cpu().numpy();task=d['task'][start].cpu().numpy()
    quart=((4*(start-d['begin'][start])//(d['end'][start]-d['begin'][start]+1)).clamp_max(3)).cpu().numpy()
    rng=np.random.default_rng(91);donors=[];kept=[]
    for i in range(len(start)):
        pool=np.flatnonzero((e!=e[i])&(quart==quart[i])&(task==task[i]))
        if len(pool):kept.append(i);donors.append(int(rng.choice(pool)))
    seeds={};cohort=dict(total=len(start),matched=len(kept),task_ids=np.unique(task[kept]).tolist(),rows=[dict(t=int(start[i]),donor=int(start[j]),task=int(task[i]),bin=int(quart[i])) for i,j in zip(kept,donors)])
    for arm,(rule,vis) in ARMS.items():
        for seed in SEEDS:
            net=ContextActor(rule,vis).cuda().eval();pt=root/'models'/f'{arm}_{seed}.pt'
            net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True)['state'])
            cache=[]
            for b in start.split(24):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    *_,native,loss,resid,indep=source_forward(net,bank,b)
                cache.append(native)
            cache=torch.cat(cache);rows=[]
            for idx in np.array_split(np.arange(len(kept)),max(1,int(np.ceil(len(kept)/20)))):
                sel=np.asarray(kept)[idx];alt=np.asarray(donors)[idx];t=start[sel];B=len(t)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    plans,y,truth,_,original,_,_,_=source_forward(net,bank,t)
                    costs=ordered_cost(plans.float(),y.float());natural=distribution(truth,rule)
                    expected=(natural*costs).sum(1);preds={};errs={}
                    for mode in ('identity','donor','reverse'):
                        hs=[]
                        for age in CANDIDATES:
                            s=t+age;ix=(s[:,None]+torch.arange(-7,1,device='cuda')).maximum(d['begin'][s,None])
                            qtick=ix-d['begin'][s,None];prev=d['action'][(ix-1).clamp_min(0)]*(qtick>0)[...,None]
                            x=(d['visual'][ix].float(),d['pose'][ix],prev,qtick,bank.language[d['task'][s]])
                            past=tuple(v[:,:-1] for v in x[:-1])+(x[-1],)
                            observed=original if mode!='donor' else cache[alt]
                            if mode=='reverse':
                                observed=original.clone();observed[:,age:]=original[:,age:].flip(1)
                            flag=torch.ones_like(s,dtype=torch.bool);block=t-d['begin'][t]
                            m,z=net.observe_plan(x,observed,block,flag);before,_=net.observe_plan(past,observed,block,flag)
                            hs.append(net.decision(m,z,before)[0])
                        gate=torch.stack(hs,1);preds[mode]=distribution(gate,rule);errs[mode]=(preds[mode]*costs).sum(1)
                for j,i in enumerate(sel):
                    row={'task':int(task[i]),'episode_begin':int(e[i]),'loss':float(expected[j]),'batch_parity_abs':float((natural[j]-preds['identity'][j]).abs().max())}
                    for mode in ('donor','reverse'):
                        row[mode+'_TV']=float(.5*(preds[mode][j]-preds['identity'][j]).abs().sum())
                        row[mode+'_regret_delta']=float(errs[mode][j]-errs['identity'][j])
                    rows.append(row)
            if not vis:assert all(max(r['donor_TV'],r['reverse_TV'])<=1e-6 for r in rows)
            seeds[f'{arm}_{seed}']=rows
    save(root/'source/plan_swap_scores.json',dict(protocol=sha(root/'source/plan_swap_protocol.json'),cohort=cohort,predictions=seeds))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['register','score']);a=p.parse_args()
    (register if a.mode=='register' else score)(a.root)

