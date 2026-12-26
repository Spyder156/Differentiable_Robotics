"""Train the same visual/feedback policies with physically available prior commands."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fit import ROOT,Policy,Bank,tensor,hashfile,macro

ARMS=[('raw','pooled'),('raw','transfer'),('inertia','transfer')]
TREAT=['no_previous','own_previous']
DEST=ROOT/'correction'


def sequence(net,x,q,txt,n,variant):
    b,t=x.shape[:2];assert t%10==0
    zero=(-n['am']/n['as']).expand(b,-1)
    if variant=='no_previous':return net(x,q,zero[:,None].expand(-1,t,-1),txt)
    lang=net.task(txt)[:,None].expand(-1,t,-1)
    grid=net.regions(net.patch(x)+net.pos).reshape(b,t//10,10,4,48).mean(2)
    bank=F.pad(grid[:,:-1],(0,0,0,0,1,0)).repeat_interleave(10,1)
    s=net.spatial_state(x,lang,torch.cat([x[:,:1],x[:,:-1]],1),bank)
    # Apply the same GRU update as streaming deployment, with its input-affine
    # image/language component batched across time.
    W=net.temporal.weight_ih_l0;hidden=net.temporal.weight_hh_l0
    stat=F.linear(s,W[:,:128],net.temporal.bias_ih_l0)+F.linear(lang,W[:,176:])
    q_robot=F.linear(q,net.robot.weight[:,:8],net.robot.bias)
    memory=x.new_zeros(b,96);previous=zero;pred=[];plans=[]
    for j in range(t):
        robot=q_robot[:,j]+F.linear(previous,net.robot.weight[:,8:])
        ir,iz,ic=(stat[:,j]+F.linear(robot,W[:,128:176])).chunk(3,-1)
        hr,hz,hc=F.linear(memory,hidden,net.temporal.bias_hh_l0).chunk(3,-1)
        reset=(ir+hr).sigmoid();update=(iz+hz).sigmoid();candidate=(ic+reset*hc).tanh()
        memory=candidate+update*(memory-candidate)
        if j%10==0:dest=net.plan(torch.cat([memory,s[:,j]],-1));plans.append(dest)
        y=net.decode(memory,s[:,j],dest,robot,x.new_full((b,1),j%10/9));pred.append(y)
        previous=((y*n['as']+n['am']).clamp(-1,1)-n['am'])/n['as']
    return torch.stack(pred,1),torch.stack(plans,1),s[:,9::10]


@torch.no_grad()
def eval_full(net,bank,src,n,text,variant):
    rows=[];error=0.
    for pos in range(0,len(bank.bounds),32):
        grp=bank.bounds[pos:pos+32];length=np.array([l//10*10 for _,l,_,_ in grp]);t=int(length.max())
        ind=tensor(np.array([st for st,l,task,e in grp])[:,None]+np.minimum(np.arange(t)[None],length[:,None]-1))
        x,q,_,=bank.input(ind,src,n);lang=text[[v[2] for v in grp]]
        y,*_=sequence(net,x,q,lang,n,variant);ref=(bank.arr['a'][ind]-n['am'])/n['as']
        if pos==0:
            state=None;prior=(-n['am']/n['as']).expand(len(grp),-1);zero=prior
            for j in range(min(40,t)):
                actual,state=net.step(x[:,j],q[:,j],prior,lang,state)
                error=max(error,float((actual-y[:,j]).abs().max()))
                prior=((actual*n['as']+n['am']).clamp(-1,1)-n['am'])/n['as'] if variant=='own_previous' else zero
        for j,(_,l,task,e) in enumerate(grp):
            mae=(y[j,:length[j]]-ref[j,:length[j]]).abs().mean(0)
            rows.append([e,task,int(length[j]),*mae.tolist()])
    return rows,error


def main(stage):
    spec=json.loads((ROOT/'design.json').read_text());DEST.mkdir(exist_ok=True)
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    if stage=='fit':
        plan=dict(derived_from='Original 36-model test and 10-episode previous-command perturbation. This corrective panel is a follow-up on reused held-out expert tasks. Native starts are separate.',arms=ARMS,treatments=TREAT,seeds=[11,22,33],steps=500,batch=32,length=30,model_width=128,clock=10,study=hashfile(ROOT/'design.json'),code=hashfile(Path(__file__)))
        (DEST/'design.json').write_text(json.dumps(plan));b=Bank(spec['splits']['train']);v=Bank(spec['splits']['validation'])
    else:b=Bank(spec['splits']['unseen']);lock=json.loads((DEST/'lock.json').read_text())
    for seed in [11,22,33]:
        for treatment in TREAT:
            for src,mode in ARMS:
                d=DEST/treatment;d.mkdir(exist_ok=True);p=d/f'{src}_{mode}_128_{seed}.pt'
                if stage=='fit' and p.exists():continue
                ck=torch.load(ROOT/'models'/p.name,map_location='cuda',weights_only=True);n=ck['norm']
                torch.manual_seed(seed);net=Policy(mode,128).cuda()
                if stage=='fit':
                    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003);draw=torch.Generator(device='cuda').manual_seed(seed+400)
                    for step in range(500):
                        inds=torch.randint(len(b.starts),(32,),generator=draw,device='cuda')
                        ix=b.starts[inds,None]+torch.arange(30,device='cuda');x,q,_=b.input(ix,src,n)
                        tgt=(b.arr['a'][ix]-n['am'])/n['as'];y,dst,z=sequence(net,x,q,text[b.tasks[inds]],n,treatment)
                        loss=F.smooth_l1_loss(y,tgt)+.1*F.smooth_l1_loss(dst,z.detach())
                        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    net.eval();rows,err=eval_full(net,v,src,n,text,treatment);tmp=p.with_suffix('.part')
                    torch.save(dict(weights=net.state_dict(),norm=n,source=src,mode=mode,width=128,seed=seed,validation_mae=macro(rows),stream_parity_max=err,training=treatment),tmp);tmp.rename(p);print(treatment,p.stem,macro(rows),err,flush=True)
                else:
                    assert hashfile(p)==lock[str(p.relative_to(DEST))]
                    new=torch.load(p,map_location='cuda',weights_only=True);net.load_state_dict(new['weights']);net.eval()
                    rows,err=eval_full(net,b,src,n,text,treatment)
                    p.with_suffix('.json').write_text(json.dumps(dict(macro=macro(rows),rows=rows,stream_parity_max=err)))
    if stage=='fit':
        files=list(DEST.glob('*/*.pt'));assert len(files)==18
        (DEST/'lock.json').write_text(json.dumps({str(p.relative_to(DEST)):hashfile(p) for p in files}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','test']);a=p.parse_args();torch.set_float32_matmul_precision('highest');torch.set_num_threads(2);main(a.stage)

