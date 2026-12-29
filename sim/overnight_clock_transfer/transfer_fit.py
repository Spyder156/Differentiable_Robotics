"""Teach legal online split hazards from the ordered errors of one frozen ACT."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import Bank
from native import read_actor
from mixer import Mixer
from transfer_design import BASE,SEEDS,atomic,register,sha

PHASES=(6,10,14)


class FrozenClock(nn.Module):
    def __init__(self,rule):
        super().__init__()
        self.net=Mixer("prefix_"+rule,width=96,layers=2)
        self.bias=nn.Parameter(torch.tensor([-.6931472,0.]))
        if rule=="turn":self.net.gain.data.fill_(4.)

    def hazard(self,z,q,p,t,g,held,phase,stats):
        vs,qs,astd=[stats[n] for n in ("vs","qs","as")]
        obs=(z-stats["vm"])/vs;robot=torch.cat(((q-stats["qm"])/qs,(p-stats["am"])/astd),-1)
        logits,bend,*_=self.net(obs,robot,t,g,(held-stats["am"])/astd)
        return (logits+self.bias[phase]).sigmoid(),bend


@torch.inference_mode()
def plans(root,bank,seed):
    weight=BASE/"strong_source"/f"bidi_{seed}.pt";motor=read_actor(weight)
    file=root/"cache"/f"plans_{seed}.npy"
    if not file.exists():
        n=len(bank.fields["task"]);tmp=file.with_suffix(".part");out=np.lib.format.open_memmap(tmp,mode="w+",shape=(n,20,7),dtype=np.float32)
        for a in range(0,n,128):
            ix=torch.arange(a,min(n,a+128),device="cuda");obs=bank.batch(ix,12,20)[0]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory=motor.mix(*obs);raw=motor.plan(memory)[0].float()
            out[a:a+len(ix)]=motor.native(raw).cpu().numpy()
        out.flush();del out;tmp.replace(file)
    return torch.tensor(np.load(file,mmap_mode="r"),device="cuda"),motor.astd


def selection(bank,task_ids,part):
    lo,hi=bank.ranges[part];ii=torch.arange(lo,hi,device="cuda");f=bank.fields
    mine=torch.isin(f["task"][ii],torch.tensor(task_ids,device="cuda"))
    return ii[mine & (ii+19<=f["end"][ii])]


def train_stats(bank,ii):
    out={};f=bank.fields
    for col,mean,sd in (("visual","vm","vs"),("pose","qm","qs"),("action","am","as")):
        x=f[col][ii[::4]].float();out[mean]=x.mean(0);out[sd]=x.std(0).clamp_min(.005)
    return out


def cost(bank,pred,scale,t):
    age=torch.arange(20,device="cuda");truth=bank.fields["action"][t[:,None]+age]
    left=pred[t];values=[]
    for h in PHASES:
        proposed=torch.cat((left[:,:h],pred[t+h,:20-h]),dim=1)
        values.append(((proposed-truth)/scale).abs().mean((1,2)))
    return torch.stack(values,1)


def weights(model,stats,bank,pred,t):
    probs=[]
    for j,h in enumerate(PHASES[:2]):
        obs=bank.batch(t+h,8,1)[0]
        v,q,prev,idx,lang=obs
        prob,_=model.hazard(v,q,prev,idx.float()*.10,lang,pred[t,h:h+10],j,stats);probs.append(prob)
    a,b=probs
    return torch.stack((a,(1-a)*b,(1-a)*(1-b)),1)


def fit(root):
    spec=register(root);torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    bank=Bank(BASE,parts=("train","validation"));(root/"cache").mkdir(exist_ok=True);(root/"models").mkdir(exist_ok=True)
    for seed in SEEDS:
        pred,unit=plans(root,bank,seed)
        for fold in (0,1):
            task_ids=[int(k) for k,v in spec["tasks"].items() if v["fold"]==fold]
            train=selection(bank,task_ids,"train");val=selection(bank,task_ids,"validation")[::7]
            assert len(set(bank.fields["task"][train].tolist())&set(k["task_index"] for k in spec["cases"] if k["fold"]==fold))==0
            stats=train_stats(bank,train);tr_cost=cost(bank,pred,unit,train);va_cost=cost(bank,pred,unit,val)
            scale=(tr_cost-tr_cost[:,1:2]).square().mean().sqrt().clamp_min(1e-4).detach()
            for rule in ("turn","direct"):
                tag=f"{rule}_{fold}_{seed}";file=root/"models"/(tag+".pt");lock=file.with_suffix(".json")
                if lock.is_file():continue
                torch.manual_seed(seed+1000*fold);torch.cuda.manual_seed(seed+1000*fold)
                m=FrozenClock(rule).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.0003,fused=True)
                gen=torch.Generator(device="cuda").manual_seed(3091+seed+1000*fold)
                best=float("inf");checks={}
                for step in range(1,1201):
                    ix=torch.randint(len(train),(32,),generator=gen,device="cuda")
                    p=weights(m,stats,bank,pred,train[ix]);c=tr_cost[ix]
                    loss=(p*((c-c[:,1:2])/scale)).sum(1).mean()+.04*(p*(p*3).clamp_min(1e-8).log()).sum(1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
                    if step%300==0:
                        with torch.no_grad():
                            probs=torch.cat([weights(m,stats,bank,pred,t) for t in val.split(64)])
                            score=float((probs*va_cost).sum(1).mean());mass=probs.mean(0).tolist()
                            checks[step]=dict(score=score,mass=mass,source_expected_regret=float(((probs*va_cost).sum(1)-va_cost.min(1).values).mean()))
                            if score<best:
                                best=score;selected=step;temp=file.with_suffix(".part")
                                torch.save(dict(state=m.state_dict(),stats=stats,mass=mass,rule=rule,fold=fold,seed=seed),temp);temp.replace(file)
                        print(tag,step,round(score,5),mass,flush=True)
                atomic(lock,dict(tag=tag,weight=sha(file),motor=spec["motor_weights"][str(seed)],protocol=sha(root/"protocol.json"),source_ids=task_ids,
                    training_blocks=len(train),validation_blocks=len(val),selected=selected,checks=checks,
                    fixed_validation_cost=float(va_cost[:,1].mean()),oracle_validation_cost=float(va_cost.min(1).values.mean()),cost_scale=float(scale)))
        del pred
    (root/"fit.complete").write_text("Twelve task-restricted clocks with frozen ACT motors.\n")


if __name__=="__main__":fit(Path(sys.argv[1]))
