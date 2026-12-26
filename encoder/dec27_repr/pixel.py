"""Matched final-block continuation on actual RGB with a corrected fixed-clock motor."""
import copy,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fit import ROOT,Policy,tensor,hashfile

sys.path.append('/workspace/aktok/grasp_branch/code')
from grasp_state import Features

OUT=ROOT/'pixel'
CK=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')


class StopPrefix(Exception):pass


def tail(vision,hidden,proj):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=vision.backbone.layernorm(vision.backbone.encoder.layer[-1](hidden))
        g=F.adaptive_avg_pool2d(h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1)
        c=vision.cls(h[:,0]).float();g=vision.grid(g.reshape(-1,16,768)).float()
    return torch.cat((((c-proj['mu2'])@proj['basis2'])[:,None],(g-proj['mu3'])@proj['basis3']),1)


def draw(rows,idx,n,seed,balanced):
    rng=np.random.default_rng(seed);groups=sorted({r['task'] for r in rows})
    selected=[]
    for j in range(n):
        task=groups[j%len(groups)] if balanced else int(rng.choice(groups))
        group=[r for r in rows if r['task']==task and r['id'] not in {u['id'] for u in selected}]
        if not group:group=[r for r in rows if r['task']==task]
        r=group[int(rng.integers(len(group)))];length=idx[r['id']][1];t=10*int(rng.integers((length-20)//10+1))
        selected.append(dict(r,t=t))
    return selected


def run():
    OUT.mkdir(exist_ok=True);spec=json.loads((ROOT/'design.json').read_text())['splits']
    idx={r['ep']:(r['start'],r['T']) for r in json.loads(Path('/workspace/aktok/frames224/index.json').read_text())}
    images=np.load('/workspace/aktok/frames224/all_img.npy',mmap_mode='r')
    train=draw(spec['train'],idx,120,4801,True);test=draw(spec['unseen'],idx,80,4802,True)
    warm=ROOT/'correction/no_previous/inertia_transfer_128_11.pt';ck=torch.load(warm,map_location='cuda',weights_only=True);norm=ck['norm']
    (OUT/'design.json').write_text(json.dumps(dict(train=train,test=test,seed=11,steps=60,frames_per_example=20,batch=2,source=hashfile(warm),encoder=hashfile(CK),analysis='Task-balanced expert command MAE over 80 new window selections on previously examined held-out tasks. Two ten-step blocks per window, true prior commands excluded throughout.')))
    vision=Features(CK).cuda().eval().requires_grad_(False)
    learned=copy.deepcopy(vision.backbone.encoder.layer[-1]);orig=vision.backbone.encoder.layer[-1];norm0=copy.deepcopy(vision.backbone.layernorm);cls0=copy.deepcopy(vision.cls);grid0=copy.deepcopy(vision.grid)
    nets=[Policy('transfer',128).cuda() for _ in range(2)]
    for net in nets:net.load_state_dict(ck['weights'])
    finalnorm=vision.backbone.layernorm;finalcls=vision.cls;finalgrid=vision.grid
    params=list(learned.parameters())+list(finalnorm.parameters())+list(finalcls.parameters())+list(finalgrid.parameters())
    for v in params:v.requires_grad_(True)
    opts=[torch.optim.AdamW(net.parameters(),lr=.00008,weight_decay=.003) for net in nets]
    opts[1].add_param_group({'params':params,'lr':.000003})
    with np.load(ROOT/'projections.npz') as f:proj={k:tensor(v) for k,v in f.items()}
    with np.load('/workspace/aktok/text_clip.npz') as f:language=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    def switch(j):
        vision.backbone.encoder.layer[-1]=learned if j else orig
        vision.backbone.layernorm=finalnorm if j else norm0;vision.cls=finalcls if j else cls0;vision.grid=finalgrid if j else grid0
    def pack(rows):
        xx=[];qq=[];aa=[]
        for row in rows:
            st=idx[row['id']][0]+row['t'];xx.append(images[st:st+20])
            with np.load(ROOT/'episodes'/row['file']) as f:qq.append(f['q'][row['t']:row['t']+20]);aa.append(f['a'][row['t']:row['t']+20])
        rgb=tensor(np.concatenate(xx)).permute(0,3,1,2).float()/255
        rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        h=[]
        def catch(_,args):h.append(args[0].detach());raise StopPrefix
        handle=vision.backbone.encoder.layer[-1].register_forward_pre_hook(catch)
        try:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for chunk in rgb.split(8):
                    try:vision.backbone(pixel_values=chunk)
                    except StopPrefix:pass
        finally:handle.remove()
        return torch.cat(h), (tensor(np.stack(qq))-norm['qm'])/norm['qs'], (tensor(np.stack(aa))-norm['am'])/norm['as'],language[[r['task'] for r in rows]]
    def step(rows,training):
        hidden,q,a,txt=pack(rows);results=[];grad=None
        for j in range(2):
            switch(j)
            with torch.set_grad_enabled(training):
                x=torch.cat([tail(vision,h,proj) for h in hidden.split(8)]).reshape(len(rows),20,17,32)
                prev=(-norm['am']/norm['as']).expand(len(rows),20,-1)
                y,d,g=nets[j](x,q,prev,txt)
                loss=F.smooth_l1_loss(y,a)+.1*F.smooth_l1_loss(d,g.detach())
                if training:
                    opts[j].zero_grad(set_to_none=True);loss.backward()
                    if j:grad=float(learned.attention.q_proj.weight.grad.norm())
                    torch.nn.utils.clip_grad_norm_(list(nets[j].parameters())+(params if j else []),1.);opts[j].step()
                results.append((y-a).abs().mean((1,2)).detach().cpu().tolist())
        return results,grad
    grads=[]
    for j in range(0,len(train),2):
        _,g=step(train[j:j+2],True);grads.append(g)
    for j,name in enumerate(['frozen','adapted']):
        switch(j);trained={}
        if j:
            selected=set(map(id,params))
            trained={key:v.detach().cpu() for key,v in vision.named_parameters() if id(v) in selected}
        torch.save(dict(weights=nets[j].state_dict(),vision=trained,norm=norm,seed=11,mode='transfer',width=128,source='inertia'),OUT/(name+'.pt'))
    weights={p.name:hashfile(p) for p in OUT.glob('*.pt')};(OUT/'lock.json').write_text(json.dumps(dict(models=weights,vision_parameters=sum(v.numel() for v in params),gradient_norms=grads,design=hashfile(OUT/'design.json'))))
    val=[[],[]]
    for k in range(0,len(test),2):
        result,_=step(test[k:k+2],False)
        for j in range(2):val[j].extend(result[j])
    tasks=np.array([r['task'] for r in test]);error=np.array(val)
    gaps=np.array([(error[1]-error[0])[tasks==t].mean() for t in np.unique(tasks)])
    boot=np.random.default_rng(1818).choice(gaps,(10000,len(gaps))).mean(1)
    result=dict(frozen=float(error[0].mean()),adapted=float(error[1].mean()),paired_delta=gaps.mean(),interval=np.percentile(boot,[2.5,97.5]).tolist(),rows=val,tasks=tasks.tolist(),gradient_min=min(grads))
    (OUT/'results.json').write_text(json.dumps(result));print({k:v for k,v in result.items() if k not in ['rows','tasks']},flush=True)

if __name__=='__main__':torch.set_num_threads(2);run()

