"""Fit a camera encoder against frozen π0.5 motor costs using source demonstrations only."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pixel_clock_model import ImageEncoder,PixelClock,MODES,probabilities,choice


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def atomic(path,obj):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(path)


def save(path,obj):
    temp=path.with_suffix('.part');torch.save(obj,temp);temp.replace(path)


def utc():return datetime.now(timezone.utc).isoformat()


def read_data(root):
    src=json.loads((root/'source.json').read_text());spec=json.loads((root/'protocol.json').read_text());rows=spec['windows'];proof=json.loads((root/'data.json').read_text())
    if sha(root/'protocol.json')!=src['protocol_sha256'] or sha(root/'costs.npz')!=src['cost_sha256'] or sha(root/'code/DESIGN.md')!=src['design_sha256']:raise ValueError('Sealed data or design changed')
    if proof['ordering']!=[r['name'] for r in rows] or proof['windows']!=2174 or proof['exact_checks']!=2174:raise ValueError('Causal history alignment failure')
    with np.load(root/'costs.npz') as cf:
        if cf['name'].tolist()!=proof['ordering']:raise ValueError('Motor costs paired to different windows')
        cost=torch.tensor(cf['cost'],device='cuda',dtype=torch.float32)
    with np.load(root/'histories.npz') as data:
        ctx=[torch.tensor(data[k],device='cuda',dtype=torch.float32) for k in ('z','q','prev','action')]
    images=torch.tensor(np.load(root/'rgb.npy',mmap_mode='r'),device='cuda',dtype=torch.uint8)
    return rows,images,*ctx,cost


def warm(folder,images,z,action,train):
    file=folder/'visual_source.pt'
    if file.is_file():return torch.load(file,weights_only=True)
    torch.manual_seed(739);net=ImageEncoder().cuda();scene=nn.Linear(64,256).cuda();act=nn.Linear(64,7).cuda()
    opt=torch.optim.AdamW([*net.parameters(),*scene.parameters(),*act.parameters()],lr=.001,weight_decay=.003)
    mu=z[train].mean((0,1));sd=z[train].std((0,1)).clamp_min(.003)
    am=action[train].mean((0,1));ad=action[train].std((0,1)).clamp_min(.01)
    logs=[]
    for k in range(300):
        ix=train[torch.randint(len(train),(192,),device='cuda')];t=torch.randint(25,(len(ix),),device='cuda')
        visual=net(images[ix,t]);lz=F.smooth_l1_loss(scene(visual),((z[ix,t]-mu)/sd).clamp(-7,7));la=F.smooth_l1_loss(act(visual),((action[ix,t]-am)/ad).clamp(-7,7))
        loss=lz+.25*la;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if (k+1)%100==0:logs.append([k+1,float(lz),float(la)])
    state={k:v.detach().cpu() for k,v in net.state_dict().items()};save(file,state)
    atomic(folder/'visual_training.json',dict(source_windows=len(train),updates=300,loss=logs,sha256=sha(file)))
    return state


@torch.no_grad()
def calibration(net,images,z,q,prev,cost,val):
    logits=torch.cat([net.logits(images[ix],z[ix],q[ix],prev[ix]) for ix in val.split(16)])
    bank=[]
    for threshold in (-1.,-.5,0.,.5,1.):
        sel=choice(logits-threshold)
        bank.append((float(cost[val,sel].mean()),abs(float(sel.float().mean())-2),abs(threshold),threshold))
    return min(bank)


def fit(root):
    for _ in range(600):
        if (root/'data.json').exists():break
        time.sleep(2)
    rows,images,z,q,prev,action,cost=read_data(root)
    val=torch.tensor([i for i,r in enumerate(rows) if r['split']=='calibration'],device='cuda')
    if len(val)!=54:raise ValueError(len(val))
    members={}
    for level in (8,1,4):
        tr=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train' and r['level']<=level],device='cuda')
        if len(tr)!=240*level:raise ValueError(len(tr))
        folder=root/'models'/f'L{level}';folder.mkdir(parents=True,exist_ok=True);init=warm(folder,images,z,action,tr)
        costs=cost[tr];scale=(costs.max(1).values-costs.min(1).values).median().clamp_min(.003)
        for seed in (11,22,33):
            for mode in MODES:
                path=folder/(mode+f'_s{seed}.pt');tag=f'L{level}/'+path.name
                if path.exists() and path.with_suffix('.json').exists():
                    members[tag]=sha(path);continue
                torch.manual_seed(seed);net=PixelClock(mode).cuda();net.vision.load_state_dict(init)
                frozen=mode.startswith('frozen');net.vision.requires_grad_(not frozen)
                ctx=net.context(z[tr],q[tr],prev[tr]);net.mu.copy_(ctx.mean((0,1)));net.sd.copy_(ctx.std((0,1)).clamp_min(.002));del ctx
                opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.0007,weight_decay=.003)
                best=None;records=[];start=time.time()
                if frozen:
                    with torch.no_grad():frozen_pix=torch.cat([net.vision(images[ix]) for ix in tr.split(32)])
                for step in range(1,601):
                    order=torch.randint(len(tr),(24,),device='cuda');ix=tr[order]
                    if frozen:
                        age=torch.arange(6,10,device='cuda');log=net.encoded_scores(frozen_pix[order],z[ix],q[ix],prev[ix],True)[:,15+age]+.55*(age-8)
                    else:log=net.logits(images[ix],z[ix],q[ix],prev[ix],True)
                    prob=probabilities(log);sc=(cost[ix]-cost[ix].amin(1,keepdim=True))/scale;target=(-sc/.45).softmax(1)
                    loss=(prob*sc).sum(1).mean()-.15*(target*prob.clamp_min(1e-8).log()).sum(1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                    if step not in (150,300,600):continue
                    selected=calibration(net,images,z,q,prev,cost,val);records.append([step,float(loss.detach()),list(selected)])
                    if best is None or selected<best:
                        best=selected;save(path,dict(mode=mode,level=level,seed=seed,state=net.state_dict(),threshold=selected[-1],step=step))
                members[tag]=sha(path);atomic(path.with_suffix('.json'),dict(weights=members[tag],source=len(tr),validation=len(val),
                    best=list(best),checkpoints=records,elapsed_s=round(time.time()-start,3),frozen_visual=frozen))
                print(utc(),level,seed,mode,records[-1],'seconds',round(time.time()-start,1),flush=True)
            if level==8 and seed==11:
                lock=folder/'native_lock.json'
                atomic(lock,dict(utc=utc(),seed=11,model_code=sha(Path(__file__).with_name('pixel_clock_model.py')),
                     protocol=sha(root/'protocol.json'),design=sha(root/'code/DESIGN.md'),fit=sha(Path(__file__)),
                     weights={mode:sha(folder/(mode+'_s11.pt')) for mode in MODES}))
    if len(members)!=36:raise ValueError(len(members))
    atomic(root/'models/lock.json',dict(utc=utc(),models=members,protocol=sha(root/'protocol.json'),design=sha(root/'code/DESIGN.md'),model_code=sha(Path(__file__).with_name('pixel_clock_model.py')),fit=sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');fit(a.root)
