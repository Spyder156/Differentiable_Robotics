"""Replay measured source observations through the deployed controller and the fit code."""
from pathlib import Path
import sys
import numpy as np
import torch
import deploy
from context import source_forward
from fit import aligned
from data import Bank
from plan_register import ARMS,SEEDS,sha,save

@torch.inference_mode()
def run(root):
    torch.set_num_threads(2);bank=Bank(root,("train","validation"));d=bank.fields
    starts=aligned(bank,"validation");starts=starts[(starts-d['begin'][starts])>=12]
    starts=starts[torch.linspace(0,len(starts)-1,steps=12,device='cuda').long()]
    natural=deploy.uniform
    # Force the second call to the final candidate so that each diagnostic
    # sees all five possible launch times. No trained weight or task input changes.
    deploy.uniform=lambda *args:float('inf')
    rows={}
    try:
        for arm in ARMS:
            for seed in SEEDS:
                model,prior,weight,_=deploy.load(root,arm,seed);cases=[]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    _,_,logits,bend,plans,_,residual,_=source_forward(model,bank,starts)
                probs=logits.sigmoid().cpu().numpy();plans=plans.cpu().numpy()
                for j,begin in enumerate(starts.tolist()):
                    base=int(d['begin'][begin]);origin=begin-base;task=int(d['task'][begin])
                    case={'suite':'source','task':task,'init':base};language=bank.language[task]
                    live=deploy.Live(model,language,case,'learned',prior)
                    for t in range(begin-7,begin):
                        live.hist.append((d['visual'][t].cpu().numpy(),d['pose'][t].cpu().numpy(),d['action'][t-1].cpu().numpy(),t-base))
                    for t in range(begin,begin+11):
                        # Hold the observation and applied-command history fixed between the
                        # two code paths. This does not make the recorded expert follow the proposed plan.
                        live.previous=d['action'][t-1].cpu().numpy()
                        live.step(d['visual'][t].cpu().numpy(),d['pose'][t].cpu().numpy(),t-base)
                        if t==begin:first=live.plan.copy()
                    assert live.ages==[2,4,6,8,10]
                    diff=np.abs(first-plans[j]);p=np.asarray(live.actual)
                    u=np.array([natural(case,origin//12,k) for k in live.ages])
                    cut=lambda ps: next((k for k,a,b in zip(live.ages,ps,u) if a>b),10)
                    expert=d['action'][begin:begin+10].cpu().numpy()
                    cases.append(dict(episode_begin=base,task=task,start=origin,
                        plan_arm_max_abs=float(diff[:,:6].max()),plan_gripper_disagreements=int((first[:,6]!=plans[j,:,6]).sum()),
                        probability_mean_abs=float(abs(p-probs[j]).mean()),probability_max_abs=float(abs(p-probs[j]).max()),
                        natural_cut_match=cut(p)==cut(probs[j]),expert_issued_arm_mae=float(np.abs(first[:,:6]-expert[:,:6]).mean()),
                        expert_issued_gripper_mismatch=float(np.mean(first[:,6]!=expert[:,6]))))
                rows[arm+'_'+str(seed)]=dict(weight=weight,cases=cases)
    finally:deploy.uniform=natural
    save(root/'source/live_parity.json',dict(scope="Frozen source-validation recordings, 12 deterministic aligned noninitial blocks per fitted camera. Exact same previous expert commands supplied to both offline and executable online pathways; force-late only for evaluating all five causal candidates.",code=sha(Path(__file__)),rows=rows))
if __name__=='__main__':run(Path(sys.argv[1]))

