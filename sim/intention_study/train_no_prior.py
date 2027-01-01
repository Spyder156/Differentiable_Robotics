"""Rebuild causal observation states and train matched continuation motors.

Every physical timestamp and issued segment is identical across the paired training
conditions. Masking is applied before both views' conditioned region attention.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from model import IntentMotor
from no_prior_motor import NoPriorMotor
from train import Bank,BATCH,R,WARM,FIRST,HORIZON,sha,write,predictions,per_tick,segments,pick
from train_sensors import episode

O=R/'no_prior';SEEDS=(11,22,33)
def registry():
    out=O/'registry.json'
    if out.exists():return
    write(out,dict(source='All 1183 fit and 131 validation public familiar demos, historical split. Independently score all 379 long episodes with all new weights locked.',
         source_trigger='In the first study, the source-held previous-control-only persistence baseline beat the mature intention on action imitation. No new native outcomes used to choose treatment.',
         parent={s:sha(R/'models'/f'intention_{s}_5400.pt') for s in SEEDS},seeds=SEEDS,updates=1800,batch=BATCH,
         cuts=sha(R/'weighting/frozen_schedule.npz'),objective='Half fixed10 plus half immutable source-teacher variable splits, equally weight intent/queue ordered action error, per-frame; no additional timing training.',
         observation='Removed: replace all seven previous applied commands with zero before frozen region query, stereo spatial and history observer, in every training and deployed tick. Normal control: complete real prior. Same remaining measured signals, warm weights, matched optimizer and batches. Frozen inherited observer originally trained with prior commands; the downstream temporal mixer, issuer, action head and executor are refit.',
         native='96 outcomes, true autonomous fixed10; 16 new task/start pairs, public benchmark spatial/object/goal/10, tasks0/4, layouts7/32, both conditions, 3 learned seeds. Earlier projects may have encountered these public cases.'))

@torch.no_grad()
def extract():
    O.mkdir(exist_ok=True);registry();d=O/'features';d.mkdir(exist_ok=True)
    rows=json.loads((R/'inputs/design.json').read_text())['splits'];seq=rows['train']+rows['validation']
    model=NoPriorMotor(True).cuda().eval();ck=R/'models/intention_11_5400.pt';model.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['state'])
    with np.load(R/'inputs/text_clip.npz') as z:text=torch.tensor(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f'),device='cuda')
    for j,r in enumerate(seq):
        p=d/f"ep{r['id']}.npz"
        if p.exists():continue
        with np.load(R/'original'/p.name) as z:rgb=torch.tensor(z['rgb'],device='cuda');q=torch.tensor(z['q'],device='cuda');a=torch.tensor(z['a'],device='cuda')
        prev=torch.cat((torch.zeros_like(a[:1]),a[:-1]))[None];lang=text[r['task']:r['task']+1]
        hidden=[]
        for im in (rgb,torch.cat((rgb[:,:,:,:1],rgb[:,:,:,:-1]),3)):
            fs=[];ws=[]
            for x in im.split(96):
                f,w=model.parent.frame_tokens(x[:,0],x[:,1]);fs.append(f);ws.append(w)
            f,w=torch.cat(fs)[None],torch.cat(ws)[None]
            h=model.parent.encode_tokens(f,w,q[None],prev,lang)
            if j==0:
                altered=model.parent.encode_tokens(f,w,q[None],torch.ones_like(prev),lang);assert torch.equal(h,altered)
            hidden.append(h[0].cpu().numpy())
        with p.with_suffix('.part').open('wb') as stream:np.savez(stream,h=hidden[0],shift=hidden[1])
        p.with_suffix('.part').replace(p)
    write(O/'features.ready.json',dict(episodes=len(seq),prior_intervention_max_change=0.,files={r['id']:sha(d/f"ep{r['id']}.npz") for r in seq}))

def bank_for(removed):
    bank=Bank()
    if removed:
        rows=json.loads((R/'inputs/design.json').read_text())['splits'];h=[];shift=[]
        for r in rows['train']+rows['validation']:
            with np.load(O/'features'/f"ep{r['id']}.npz") as z:h.append(z['h']);shift.append(z['shift'])
        assert sum(map(len,h))==len(bank.h)
        bank.h=torch.tensor(np.concatenate(h),device='cuda');bank.shift=torch.tensor(np.concatenate(shift),device='cuda')
    return bank

@torch.inference_mode()
def evaluate(m,bank,pinned):
    vals=[];ids=bank.ids['validation']
    for i in range(0,len(ids),96):
        ii=ids[i:i+96];x,_,a=bank.batch(ii);cmd,intent,*_=predictions(m,x);item=[]
        for p in (cmd,intent):
            native=m.native(p);err=(native[...,:6]-a[:,None,:,:6]).abs().mean(-1);jaw=((native[...,6]>0)!=(a[:,None,:,6]>0)).float()
            for cut in (torch.full((len(ii),),10-FIRST,device='cuda'),torch.as_tensor(pinned[ii],device='cuda')):
                item.extend((pick(segments(err),cut).cpu().numpy(),pick(segments(jaw),cut).cpu().numpy()))
        vals.append(np.stack(item,-1))
    val=np.concatenate(vals)
    return val,ids

def train():
    (O/'models').mkdir(exist_ok=True);torch.set_num_threads(1)
    with np.load(R/'weighting/frozen_schedule.npz') as z:pinned=z['cut']-FIRST
    selected={}
    for name in ('normal','removed'):
        bank=bank_for(name=='removed')
        for seed in SEEDS:
            m=NoPriorMotor(name=='removed').cuda()
            source=R/'models'/f'intention_{seed}_5400.pt'
            m.load_state_dict(torch.load(source,weights_only=True,map_location='cpu')['state'])
            for md in (m.path,m.reference,m.plan_view):md.requires_grad_(False)
            orig=list(m.parent.motor.parameters());base={id(x) for x in orig}
            new=[p for p in m.parameters() if p.requires_grad and id(p) not in base]
            opt=torch.optim.AdamW([{'params':new,'lr':.00020},{'params':orig,'lr':.00007}],weight_decay=.001)
            rng=np.random.default_rng(14100+seed);draw=hashlib.sha256();schedule=hashlib.sha256();start=time.monotonic()
            for step in range(1,1801):
                ids=rng.choice(bank.ids['train'],BATCH,replace=False);draw.update(ids.tobytes());schedule.update(pinned[ids].tobytes())
                raw,shift,a=bank.batch(ids);mask=torch.as_tensor((np.arange(BATCH)+step)%8==0,device='cuda')
                y,live,*_=predictions(m,torch.where(mask[:,None,None],shift,raw))
                c=(segments(per_tick(m,y,a))+segments(per_tick(m,live,a)))*.5
                loss=.5*(c[:,10-FIRST].mean()+pick(c,torch.as_tensor(pinned[ids],device='cuda')).mean())
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            val,ids=evaluate(m,bank,pinned);p=O/'models'/f'{name}_{seed}_1800.pt';tmp=p.with_suffix('.part')
            torch.save(dict(state=m.state_dict(),removed=(name=='removed'),seed=seed,kind='intention',steps=1800),tmp);tmp.replace(p)
            np.savez_compressed(p.with_suffix('.npz'),errors=val,task=bank.task[ids],episode=bank.eids[ids])
            rec=dict(sha256=sha(p),weights=sha(p),source_sha=sha(source),case=name,removed=(name=='removed'),updates=1800,seed=seed,draw_sha256=draw.hexdigest(),
                schedule_sha256=schedule.hexdigest(),validation=val.mean(0).tolist(),fields=['command_fixed_arm','command_fixed_jaw','command_pinned_arm','command_pinned_jaw','intention_fixed_arm','intention_fixed_jaw','intention_pinned_arm','intention_pinned_jaw'],seconds=time.monotonic()-start)
            write(p.with_suffix('.json'),rec);selected[f'{name}_{seed}']=rec['sha256'];print('NO PRIOR',name,seed,rec['validation'][4:6],flush=True)
    for seed in SEEDS:
        normal=json.loads((O/'models'/f'normal_{seed}_1800.json').read_text());removed=json.loads((O/'models'/f'removed_{seed}_1800.json').read_text())
        assert normal['source_sha']==removed['source_sha'] and normal['draw_sha256']==removed['draw_sha256'] and normal['schedule_sha256']==removed['schedule_sha256']
    write(O/'selected.json',dict(seeds=SEEDS,updates=1800,mode='fixed10 intention',weights=selected,registration=sha(O/'registry.json')))

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    import sys
    {'features':extract,'fit':train}[sys.argv[1]]()
if __name__=='__main__':main()
