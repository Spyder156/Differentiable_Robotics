"""Close the loop through the trained action-conditioned world prediction, at identical motor budget."""
import argparse,copy,json,os
from pathlib import Path
import numpy as np
import torch
import native
from data import Dataset
from fit import source_forks
from motion import Heads
from servo_head import feature,singleton,predict,choices,load
from streams import wait,write,digest
BaseController=native.Controller
MODES={"displacement_mean":("displacement","mean"),"displacement_motion":("displacement","motion"),"attention_motion":("attention_physical","motion"),"displacement_image":("displacement","image"),"attention_image":("attention_physical","image"),"original_image":("original","image")}

def folders(root):
    tmp=root/"world_servo";base=root/"results/world";base.mkdir(exist_ok=True);(tmp/"results").mkdir(exist_ok=True,parents=True)
    for p,t in ((tmp/"code",root/"code"),(tmp/"source",root/"source"),(tmp/"core",root/"core"),(tmp/"results/servo",base),(tmp/"sim.ready",root/"sim.ready")):
        if not p.exists():p.symlink_to(t)
    return tmp,base

def register(root):
    _,b=folders(root);q=json.loads((root/"results/servo/protocol.json").read_text());cases=[]
    for row in [r for r in q["cases"] if r["init"]==41]:
        c=copy.deepcopy(row);c["init"]=31;c["key"]=c["key"].replace("_i41","_i31");c["goals"]=c["goals"][:2];cases.append(c)
    q.update(cases=cases,test_arms=[*MODES,"hold","replay"],estimators=MODES,scope="Separate actual world-model controller. 24 instructions × one fresh init31 × two prechosen 24-control image goals. Four planning opportunities with seven candidate fixed native commands; predicted visual or measured-motor effects are computed before taking action. Fit any bias on 192 source physical states; choose distance/bias on 60 held calibration states before staging test. Source features and weights may have historical source exposure. Raw task labels, contacts and target coordinates unavailable.")
    p=b/"protocol.json";canon=json.loads(json.dumps(q))
    if p.exists():assert json.loads(p.read_text())==canon
    else:write(p,canon)

def visual_cost(pred,goals,scale,kind):
    # pred [B,K,c,d] for K alternative commands, goal [B,G,c,d] from G exterior images.
    x=(pred/scale).flatten(-2);y=(goals/scale).flatten(-2)
    if kind=="cos":return 1-torch.nn.functional.normalize(y,dim=-1)@torch.nn.functional.normalize(x,dim=-1).transpose(-1,-2)
    return (y[:,:,None]-x[:,None]).square().mean(-1)

def scored(a,q):
    index=torch.arange(len(q),device=q.device)[:,None];true=q
    d=(q[index,a]-true)*q.new_tensor([1,1,1,.5]);return dict(mm=float(d.norm(dim=-1).mean()),acc=float((a==torch.arange(7,device=q.device)[None]).float().mean()))

@torch.inference_mode()
def common(root,ds,camera,ids,h,view=0):
    m=load(root,camera,11);head=Heads().cuda().eval();head.load_state_dict(torch.load(root/"results/models"/(camera+"_11.pt"),weights_only=True,map_location="cuda")["heads"])
    c=torch.load(root/"results/servo/heads"/(camera+"_11.pt"),weights_only=True,map_location="cuda");spec=c["horizons"][(4,8).index(h)]
    entries=[]
    for j in range(0,len(ids),12):
        ix=ids[j:j+12];z,obs,world,qp,w=source_forks(ds,m,head,camera,ix,h,view,full=True)
        cur=z[:,0,-2];raw=w["initial"];goal=singleton(m,w["end"]);init=singleton(m,raw)
        xx=feature(cur[:,None].expand_as(goal),init[:,None].expand_as(goal),goal,c["projection"])
        desired=predict(xx,spec["head"]);entries.append(dict(q=w["delta_q"]*1000,world=world,goal=w["end"]-raw[:,None],qp=qp*1000,desired=desired))
    return {k:torch.cat([x[k] for x in entries]) for k in entries[0]}

def action(data,cfg,mode,kind,bias):
    if mode=="image":
        p=data["world"]+(cfg["vb"] if bias else 0);return visual_cost(p,data["goal"],cfg["scale"],kind).argmin(-1)
    if mode=="mean":eff=cfg["effects"][None].expand(len(data["q"]),-1,-1)
    else:eff=data["qp"]+(cfg["qb"] if bias else 0)
    dist=(data["desired"][:,:,None]-eff[:,None])*eff.new_tensor([1,1,1,.5]);return dist.square().sum(-1).argmin(-1)

@torch.inference_mode()
def fit(root):
    _,base=folders(root);wait(root/"results/servo/source_lock_11.json");ds=Dataset(root)
    configs={};selection={};models=sorted({r[0] for r in MODES.values()});source_objs={}
    for m in models:
        for h in (4,8):
            tr=common(root,ds,m,ds.fork_groups["train"],h);val=common(root,ds,m,ds.fork_groups["validation"],h)
            config=dict(vb=(tr["goal"]-tr["world"]).mean(0),qb=(tr["q"]-tr["qp"]).mean(0),effects=tr["q"].mean(0),
                        scale=ds.dvec[(4,8).index(h)+2].clamp_min(.0002))
            configs[m+str(h)]={k:v.cpu() for k,v in config.items()}
            for name,(camera,mode) in MODES.items():
                if m!=camera:continue
                candidates=[]
                for metric in (["cos","mse"] if mode=="image" else ["mm"]):
                    for bias in ([False,True] if mode!="mean" else [False]):
                        dec=action(val,config,mode,metric,bias);stats=scored(dec,val["q"])
                        candidates.append(dict(metric=metric,bias=bias,**stats))
                select=min(range(len(candidates)),key=lambda j:candidates[j]["mm"])
                selection[name+str(h)]=dict(chosen=candidates[select],all=candidates)
    p=base/"world.pt";torch.save(configs,p)
    write(base/"source_lock_11.json",dict(models=MODES,selection=selection,heads=digest(p),code=digest(Path(__file__)),source=digest(root/"results/source_lock.json"),protocol=digest(base/"protocol.json")))
    out={}
    for m in models:
        for h in (4,8):
            cfg={k:v.cuda() for k,v in configs[m+str(h)].items()};dat=common(root,ds,m,ds.fork_groups["test"],h)
            for name,(which,mode) in MODES.items():
                if m!=which:continue
                c=selection[name+str(h)]["chosen"];d=action(dat,cfg,mode,c["metric"],c["bias"])
                out[name+str(h)+"_choices"]=d.cpu().numpy()
            out["truth"+str(h)]=dat["q"].cpu().numpy()
    np.savez_compressed(base/"independent_forks.npz",**out)

class PlanningController(BaseController):
    def __init__(self,tmp,name,seed,reader):
        camera,self.mode=MODES[name];root=tmp.parent;super().__init__(root,camera,seed,reader)
        self.name=name;self.cam=camera;self.w=Heads().cuda().eval();self.w.load_state_dict(torch.load(root/"results/models"/(camera+"_11.pt"),weights_only=True,map_location="cuda")["heads"])
        base=tmp/"results/servo";self.world=torch.load(base/"world.pt",weights_only=True,map_location="cuda")
        self.selections=json.loads((base/"source_lock_11.json").read_text())["selection"]
        self.cmd=torch.tensor(json.loads((base/"protocol.json").read_text())["commands"],device="cuda").float()
    @torch.inference_mode()
    def begin(self,history,actions,goal):
        super().begin(history,actions,goal);self.rawgoal=torch.tensor(self.reader(goal),device="cuda").float()
    @torch.inference_mode()
    def select(self,dt):
        cfg=self.world[self.cam+str(dt)];c=self.selections[self.name+str(dt)]["chosen"]
        m=torch.arange(8,device="cuda")[None,None].expand(1,7,-1)<dt;plan=self.cmd[None,:,None]*m[...,None];time=self.cmd.new_full((1,7),dt/20)
        delta,phys=self.w.future(self.z[None],plan,m,time)
        head=self.cfg["horizons"][(4,8).index(dt)]["head"];desired=predict(feature(self.z,singleton(self.model,self.zraw),self.goal,self.cfg["projection"]),head)
        target=self.rawgoal-self.zraw
        if self.mode=="image":
            if c["bias"]:delta=delta+cfg["vb"]
            score=visual_cost(delta,target[None,None],cfg["scale"],c["metric"]);choice=int(score[0,0].argmin())
        else:
            effect=cfg["effects"] if self.mode=="mean" else phys[0]*self.cmd.new_tensor([18,18,18,25])+(cfg["qb"] if c["bias"] else 0)
            choice=int(choices(desired,effect))
        return choice,desired.cpu().numpy()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","fit","capture","deploy"]);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=2);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=="register":register(a.root)
    elif a.mode=="fit":fit(a.root)
    else:
        tmp,_=folders(a.root);native.Controller=PlanningController;a.root=tmp;a.port=(22740 if a.mode=="capture" else 22750)+a.part;a.seed=11;a.only="";native.main(a)
