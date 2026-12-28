"""Fit shared ACT parameters through both physical output streams on identical demonstration windows."""
from pathlib import Path
import argparse
import copy
import hashlib
import io
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

MODES=("ema_ema","ema_raw","raw_raw")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DualBank:
    def __init__(self,root,rows):
        from train_actor import Bank
        self.bank=Bank(root,rows,"dino")
        v=self.bank.d["v"]
        smooth=np.empty((len(v),17,32),np.float16)
        raw=v.cpu().numpy()
        for off,n in self.bank.ranges:
            x=raw[off:off+n];ema=x[0].astype("f")
            for t,z in enumerate(x):
                if t:ema=.25*z.astype("f")+.75*ema
                smooth[off+t]=ema
        self.ema=torch.from_numpy(smooth).cuda()

    def index(self,t):
        raw,q,p,task,a,fq,valid=self.bank.index(t);hist=(t[:,None]+torch.arange(-5,1,device="cuda")).maximum(self.bank.d["begin"][t,None])
        return raw,self.ema[hist].float(),q,p,task,a,fq,valid


def objective(net,bank,idx,lang,mode,training):
    raw,ema,q,p,task,a,fq,valid=bank.index(idx);target=(a-net.am)/net.astd
    arm,jaw=mode.split("_");v={"raw":raw,"ema":ema};B=len(idx)
    # The padded histories and targets are identical in both streams; only the camera may change.
    duplicate=lambda x:torch.cat((x,x))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        h=net.observe(torch.cat([v[arm],v[jaw]]),duplicate(q),duplicate(p),duplicate(lang[task]))
        encoded=net.ctx(h+net.pos);latent=h.new_zeros(2*B,32);kl=latent.sum()
        if training:
            targets=duplicate(target);mask=duplicate(valid)
            post=torch.cat([encoded[:,-1:],net.label(targets)],1)+net.postpos
            mean,logvar=net.gaussian(net.post(post,src_key_padding_mask=torch.cat([torch.zeros_like(mask[:,:1]),~mask],1))[:,0]).chunk(2,-1)
            logvar=logvar.clamp(-10,6)
            eps=torch.randn_like(mean[:B])
            latent=mean+duplicate(eps)*torch.exp(.5*logvar)
            kl=(-.5*(1+logvar-mean.square()-logvar.exp())).sum(-1).mean()
        decoded=net.dec(net.query.expand(2*B,-1,-1),torch.cat([encoded,net.latent(latent)[:,None]],1))
        pred=net.arm(decoded);pose=net.pose(decoded)
    cmd=torch.cat([pred[:B,:,:6],pred[B:,:,6:]],-1).float()
    err=(cmd-target).abs().mean(-1)
    # Predict hand pose from the arm branch and measured finger joints from the jaw branch.
    pos=torch.cat([pose[:B,:,:6],pose[B:,:,6:]],-1).float()
    perstep=(pos-(fq-q[:,-1:])/net.qs).abs().mean(-1)
    return ((err+.12*perstep)*valid).sum()/valid.sum()+.025*kl,(err*valid).sum()/valid.sum()


@torch.no_grad()
def evaluate(net,bank,lang,mode):
    net.eval();n=0;total=0.
    for t in torch.arange(0,bank.bank.n,31,device="cuda").split(96):
        _,err=objective(net,bank,t,lang,mode,False)
        total+=float(err)*len(t);n+=len(t)
    return total/n


def send(name,state,receipt):
    import struct
    buffer=io.BytesIO();torch.save(state,buffer)
    blob=buffer.getvalue();receipt["weight"]=hashlib.sha256(blob).hexdigest()
    head=json.dumps(dict(name=name,length=len(blob),receipt=receipt)).encode()
    out=sys.stdout.buffer;out.write(struct.pack("!I",len(head))+head+blob);out.flush()


def receive(dest):
    import struct
    dest.mkdir(parents=True,exist_ok=True)
    while head:=sys.stdin.buffer.read(4):
        if len(head)!=4:raise EOFError("Incomplete checkpoint header")
        meta=json.loads(sys.stdin.buffer.read(struct.unpack("!I",head)[0]));name=meta["name"];n=meta["length"]
        assert name in {f"{m}_{s}"for m in MODES for s in (11,22)}
        blob=sys.stdin.buffer.read(n);assert len(blob)==n and hashlib.sha256(blob).hexdigest()==meta["receipt"]["weight"]
        p=dest/(name+".pt");tmp=p.with_suffix(".part");tmp.write_bytes(blob);tmp.replace(p)
        p.with_suffix(".json").write_text(json.dumps(meta["receipt"],indent=2)+"\n")
        print(name,meta["receipt"]["chosen"],meta["receipt"]["validation"],flush=True)


def fit(args):
    root=args.root;area=root/"joint_fit";sys.path.insert(0,str(root/"inputs"));sys.path.insert(0,str(area/"code"))
    from train_actor import Actor,language
    torch.set_float32_matmul_precision("high")
    source=args.data.parent
    splits=json.loads((args.data/"design.json").read_text())["splits"];lang=language(source)
    train=DualBank(source,splits["train"]);val=DualBank(source,splits["validation"])
    spec={} if args.pilot else json.loads((area/"protocol.json").read_text())
    log=lambda *xs:print(*xs,file=sys.stderr,flush=True)
    if not args.pilot:assert sha(Path(__file__))==spec["code"]["fit.py"]and sha(args.data/"design.json")==spec["source_design"]
    for seed in ((11,)if args.pilot else (11,22)):
        for mode in (("ema_raw",)if args.pilot else MODES):
            name=f"{mode}_{seed}"
            if name in args.skip.split(","):continue
            torch.manual_seed(seed);net=Actor().cuda()
            for k,mu,sd in [("q","qm","qs"),("a","am","astd")]:
                getattr(net,mu).copy_(train.bank.d[k].mean(0));getattr(net,sd).copy_(train.bank.d[k].std(0).clamp_min(.005))
            init=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()for v in net.state_dict().values())).hexdigest()
            rng=torch.Generator(device="cuda").manual_seed(seed+383)
            opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0003)
            steps=args.pilot if args.pilot else spec["steps"];scores={};best=float("inf");winning=None;batchhash=hashlib.sha256();initial=time.monotonic();torch.cuda.synchronize()
            for step in range(1,steps+1):
                if step==int(steps*2/3)+1:
                    for group in opt.param_groups:group["lr"]=.00018
                net.train();t=torch.randint(train.bank.n,(80,),generator=rng,device="cuda")
                if step<=3 or step%500==0:batchhash.update(t.cpu().numpy().tobytes())
                cost,_=objective(net,train,t,lang,mode,True);opt.zero_grad(set_to_none=True);cost.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
                if args.pilot and step in (10,steps):
                    torch.cuda.synchronize();log("PILOT",step,time.monotonic()-initial)
                if not args.pilot and (step%500==0 or step==steps):log(name,step,round(float(cost),5),round(time.monotonic()-initial,1))
                if not args.pilot and step in spec["checkpoints"]:
                    score=evaluate(net,val,lang,mode);scores[str(step)]=score
                    if score<best:
                        best=score;winning=step;state={k:v.detach().cpu().clone()for k,v in net.state_dict().items()}
            if not args.pilot:
                send(name,state,dict(seed=seed,mode=mode,steps=steps,batch=80,examples=80*steps,chosen=winning,validation=scores,source_design=spec["source_design"],
                                     source_init=init,sampled_index_digest=batchhash.hexdigest(),protocol=sha(area/"protocol.json"),
                                     sec=time.monotonic()-initial))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","receive"));p.add_argument("root",type=Path);p.add_argument("--data",type=Path);p.add_argument("--pilot",type=int,default=0);p.add_argument("--skip",default="")
    args=p.parse_args();receive(args.root) if args.mode=="receive" else fit(args)
