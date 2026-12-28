"""Retrieve ordered source motor fragments by the live instruction, visual scene, and state."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from compact import Projection
from data import Bank
from native import Controller,read_actor,atomic_json
from register import sha

STAGES=("frozen_full","paired_memory","shuffled_memory")


def register(root):
    study=root/"fragments";study.mkdir(exist_ok=True)
    for n in ("models","native","locks","library"):(study/n).mkdir(exist_ok=True)
    spec=dict(seeds=[11,22,33],stages=list(STAGES),steps=6000,batch=128,validation=[2000,4000,6000],
              cases=[dict(suite=s,task=k,init=i,exposure="unseen"if s=="10"else"familiar")for s in ("spatial","object","goal","10")for k in (range(10)if s=="10"else (0,4,8))for i in (1,44)],
              question="Can the ordered physical action fragments of other source episodes be retrieved and combined with a capable ACT command stream on genuinely new instructions? Primary paired vs shuffled-value recall on all ten unseen tasks. Secondary: familiar tasks, original ACT and named subject lifts.",
              eligibility="Only the same original 1183 training episodes in the support bank, sampled every 8 controls, with at least ten actual remaining steps. Source query windows sampled every 4 steps, including terminal windows. Query and support may not belong to the same source demonstration; the shuffled policy also excludes its reassigned value's source episode. Validation and all motor evaluation tasks supply no memory values.",
              motor="Use the fixed causal ACT fit per seed. Evaluate it exactly once per ten applied controls. Re-rank causal nearest support histories with shared scene/goal embeddings; separate learned mixtures for arm and gripper combine the base and retrieved ordered sequences. The ACT parent remains fixed while the readout is trained on all valid ordered controls. Matched shuffled policy has the same weights at initialization and same source updates. Deterministic association corruption affects bank values only. All methods retain identical planner call and control limits.",
              source_selection="Choose 2k,4k or6k update by lowest demonstrated validation native arm L1 plus .2 continuous jaw logistic loss. No per-task threshold or test-based parameter choice.",precision="Pack descriptor, parent command and normalized source support to FP16 at the same boundaries during fitting and native inference. Native neighbor search and reranking use float32 and historical ACT precision.",code=sha(Path(__file__)),base=sha(root/"protocol.json"))
    path=study/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==spec
    else:atomic_json(path,spec)
    return study,spec


def descriptor(cells,mem,q,prev,lang):
    reg=cells[:,1:].reshape(-1,4,4,32).reshape(-1,2,2,2,2,32).mean((2,4)).flatten(1)
    scene=torch.cat([cells[:,0],reg],-1)
    return torch.cat([mem.float(),scene,q,prev,lang],-1)


@torch.inference_mode()
def library(root,seed):
    study,spec=register(root);out=study/"library"/f"source_{seed}.pt"
    if out.exists():return
    b=Bank(root,("train","validation"));motor=read_actor(root/"models"/f"causal_{seed}.pt");proj=Projection(root/"camera_study/assets/projections.npz")
    data={};torch.set_float32_matmul_precision("highest")
    for dom in ("train","validation"):
        ep=[];ticks=[];source=[];task=[]
        for j,(_,k,first,n) in enumerate(b.episodes[dom]):
            for i in range(0,n,4):
                ticks.append(first+i);ep.append(j);task.append(k);source.append(i%8==0 and n-i>=10 and dom=="train")
        accum={k:[]for k in ("x","base","target","valid")}
        for ix in torch.tensor(ticks,device="cuda").split(128):
            obs,actions,_,valid,_,_=b.batch(ix,12,20);z,q,p,t,lang=obs
            with torch.autocast("cuda",dtype=torch.bfloat16):mixed=motor.mix(*obs);cmd=motor.plan(mixed)[0].float()*motor.astd+motor.am
            x=descriptor(proj(z[:,-1]),mixed[:,-1],q[:,-1],p[:,-1],lang)
            for k,a in (("x",x.half()),("base",cmd.half()),("target",actions.half()),("valid",valid)):accum[k].append(a.cpu())
        data[dom]={k:torch.cat(a)for k,a in accum.items()}
        data[dom].update(episode=torch.tensor(ep),source=torch.tensor(source),task=torch.tensor(task),ticks=torch.tensor(ticks))
    tmp=out.with_suffix(".part");torch.save(data,tmp);tmp.replace(out)
    print(seed,"support",data["train"]["source"].sum().item(),"source+calibration windows",len(data["train"]["x"]),len(data["validation"]["x"]),flush=True)


class FragmentHead(nn.Module):
    def __init__(self,n):
        super().__init__();self.sensor=nn.Sequential(nn.Linear(n-512,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64))
        self.goal=nn.Sequential(nn.Linear(512,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32))
        self.scales=nn.Parameter(torch.tensor([2.4,1.5]))
        self.read=nn.Sequential(nn.Linear(64+32+14,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,2+20*7))
        nn.init.zeros_(self.read[-1].weight);nn.init.zeros_(self.read[-1].bias)
        with torch.no_grad():self.read[-1].bias[:2].fill_(-1.8)
    def embed(self,x):return F.normalize(self.sensor(x[...,:-512]),dim=-1),F.normalize(self.goal(x[...,-512:]),dim=-1)
    def forward(self,x,base,keys,values,eligible):
        uq,ug=self.embed(x);kq,kg=self.embed(keys)
        alpha=self.scales.exp().clamp_max(48)
        score=(uq[:,None]*kq).sum(-1)*alpha[0]+(ug[:,None]*kg).sum(-1)*alpha[1]
        weight=score.masked_fill(~eligible,-1e5).softmax(-1)
        prior=(weight[...,None,None]*values).sum(1)
        stat=torch.cat([uq,ug,base.mean(1),prior.mean(1)],-1);adjust=self.read(stat)
        gate=adjust[:,:2].sigmoid();g=torch.cat([gate[:,:1].expand(-1,6),gate[:,1:2]],-1)[:,None]
        pred=(1-g)*base+g*prior+.25*adjust[:,2:].reshape(-1,20,7).tanh()
        return pred,gate,weight


def coarse(x):
    def unit(t):return F.normalize(t.float(),dim=-1)
    return unit(x[:,:192]),unit(x[:,192:352]),unit(x[:,352:367]),unit(x[:,367:])


@torch.no_grad()
def neighbors(x,table,sup,ep=None):
    a,b,c,d=coarse(x);p,q,u,v=table
    sim1=b@q.T;sim2=a@p.T;sim3=c@u.T;sim4=d@v.T
    scores=[sim1+.2*sim3,sim2+.35*sim3,sim1+.7*sim3+.7*sim4]
    if ep is not None:
        for val in scores:val.masked_fill_(ep[:,None]==sup[None],-1e4)
    ids=torch.cat([val.topk(32,1).indices for val in scores],1)
    ids=ids.sort(1).values;mask=torch.ones_like(ids,dtype=torch.bool);mask[:,1:]=ids[:,1:]!=ids[:,:-1]
    return ids,mask


def command_cost(pred,y,valid):
    arm=(pred[...,:6].clamp(-1,1)-y[...,:6]).abs().mean(-1)
    jaw=F.softplus(-4*pred[...,6]*y[...,6])/4
    return ((arm+.2*jaw)*valid).sum()/valid.sum()


def prepare_rows(data):
    train=data["train"];ids=train["source"].cuda();mean=train["x"].float().mean(0);sd=train["x"].float().std(0).clamp_min(.02)
    for part in data.values():
        for k,val in part.items():part[k]=val.cuda()
        part["x"]=((part["x"].float()-mean.cuda())/sd.cuda()).clamp(-8,8)
    sup=train["x"][ids].half().float();eps=train["episode"][ids];values=train["target"][ids].float();table=coarse(sup)
    for name,part in data.items():
        pairs=[neighbors(part["x"][i:i+256],table,eps,part["episode"][i:i+256] if name=="train"else None)for i in range(0,len(part["x"]),256)]
        part["ix"]=torch.cat([a for a,b in pairs]);part["eligible"]=torch.cat([b for a,b in pairs])
    return mean,sd,sup,eps,values


def fit(root,seed):
    study,spec=register(root);p=study/"library"/f"source_{seed}.pt";data=torch.load(p,weights_only=True)
    mean,sd,sup,eps,values=prepare_rows(data);train=data["train"];valid=data["validation"];source_ids=torch.where(train["source"])[0]
    for kind in STAGES[1:]:
        out=study/"models"/f"{kind}_{seed}.pt"
        if out.with_suffix(".json").exists():continue
        torch.manual_seed(seed+91);net=FragmentHead(sup.shape[-1]).cuda()
        vg=torch.Generator(device="cpu").manual_seed(seed+219)
        perm=torch.randperm(len(values),generator=vg).cuda() if kind=="shuffled_memory"else torch.arange(len(values),device="cuda")
        assert kind!="shuffled_memory"or (perm!=torch.arange(len(perm),device=perm.device)).float().mean()>.995
        vals=values[perm];veps=eps[perm];opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.0003)
        bg=torch.Generator(device="cuda").manual_seed(seed+347);digest=hashlib.sha256();best=1e9;scores={};start=time.monotonic()
        def compute(part,ids,training):
            ix=part["ix"][ids];ok=part["eligible"][ids]
            if training:ok=ok&(veps[ix]!=part["episode"][ids,None])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred,gate,w=net(part["x"][ids],part["base"][ids].float(),sup[ix],vals[ix],ok)
            return command_cost(pred.float(),part["target"][ids].float(),part["valid"][ids]),gate
        for step in range(1,spec["steps"]+1):
            ids=torch.randint(len(train["x"]),(spec["batch"],),device="cuda",generator=bg)
            if step%100==0:digest.update(ids.cpu().numpy().tobytes())
            cost,_=compute(train,ids,True);opt.zero_grad(set_to_none=True);cost.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
            if step in spec["validation"]:
                total=weight=0.;gates=[]
                with torch.inference_mode():
                    for ix in torch.arange(len(valid["x"]),device="cuda").split(128):
                        value,gate=compute(valid,ix,False);count=int(valid["valid"][ix].sum());total+=count*float(value);weight+=count;gates.append(gate.float().cpu())
                scores[step]=dict(ordered_cost=total/weight,mean_gate=torch.cat(gates).mean(0).tolist())
                if total/weight<best:
                    chosen=step;best=total/weight;tmp=out.with_suffix(".part")
                    torch.save(dict(state=net.state_dict(),mean=mean,sd=sd,source=sup.half().cpu(),values=vals.half().cpu(),source_row=source_ids.cpu(),value_row=source_ids[perm].cpu()),tmp);tmp.replace(out)
        atomic_json(out.with_suffix(".json"),dict(weights=sha(out),parent=sha(root/"models"/f"causal_{seed}.pt"),protocol=sha(study/"protocol.json"),source=sha(p),kind=kind,seed=seed,source_support=len(sup),train_queries=len(train["x"]),validation_queries=len(valid["x"]),chosen=chosen,selection=scores,batch_schedule=digest.hexdigest(),seconds=time.monotonic()-start))
        print(kind,seed,chosen,scores[chosen],flush=True)


class Recall:
    def __init__(self,checkpoint):
        ck=torch.load(checkpoint,map_location="cuda",weights_only=True)
        self.model=FragmentHead(len(ck["mean"])).cuda().eval();self.model.load_state_dict(ck["state"])
        self.mean=ck["mean"].float();self.sd=ck["sd"].float();self.keys=ck["source"].float();self.values=ck["values"].float();self.table=coarse(self.keys)
        self.keyrow=ck["source_row"];self.valrow=ck["value_row"]
    def __call__(self,x,base):
        x=((x.half().float()-self.mean)/self.sd).clamp(-8,8);base=base.half().float();ix,ok=neighbors(x,self.table,None)
        with torch.autocast("cuda",dtype=torch.bfloat16):pred,gate,att=self.model(x,base,self.keys[ix],self.values[ix],ok)
        rank=att.float().topk(4,dim=1);row=ix.gather(1,rank.indices)[0]
        meta=[v.cpu().numpy()for v in (self.keyrow[row],self.valrow[row],rank.values[0],gate[0].float())]
        a=pred.float();a=torch.cat([a[...,:6].clamp(-1,1),torch.where(a[...,6:]>0,1.,-1.)],-1)
        return a,meta


class FragmentController(Controller):
    def __init__(self,actor,language,project,recall):
        super().__init__(actor,language);self.proj=project;self.recall=recall;self.extra=[]
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t));mem=None
        if not t%10:
            inputs=self.batch()
            with torch.autocast("cuda",dtype=torch.bfloat16):mem=self.actor.mix(*inputs);out=self.actor.plan(mem)[0].float()
            native=out*self.actor.astd+self.actor.am;x=descriptor(self.proj(inputs[0][:,-1]),mem[:,-1],inputs[1][:,-1],inputs[2][:,-1],inputs[4])
            plan,meta=self.recall(x,native);self.extra.append(meta);self.plan=plan[0].cpu().numpy();self.age=0
        cmd=self.plan[self.age].copy();self.previous=cmd;self.age+=1;return cmd,mem
    def measurements(self):
        return {k:np.stack(v)for k,v in zip(("support_key_rows","support_value_rows","support_weights","arm_jaw_recall"),zip(*self.extra))}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","library","fit"));p.add_argument("root",type=Path);p.add_argument("--seed",type=int);a=p.parse_args()
    register(a.root)
    if a.command in ("library","fit"):library(a.root,a.seed)
    if a.command=="fit":fit(a.root,a.seed)
