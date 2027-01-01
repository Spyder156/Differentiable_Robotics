"""Strictly held long-instruction expert action scoring after all selection is frozen."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time
import numpy as np
import torch
import train_data as data
from model import IntentMotor
from direct_motor import DirectMotor
from train import R,FIRST,HORIZON,WARM,segments,predictions,chosen,write,sha
from train_direct import predict as direct_predict

O=R/'unseen'
def roster():
    rows=json.loads((R/'inputs/design.json').read_text())['splits']['unseen']
    assert set(r['task'] for r in rows)==set(range(10)) and len(rows)==379
    return rows

def download():
    rows=roster();O.mkdir(exist_ok=True)
    write(O/'predeclared.json',dict(rows=rows,source_revision='a4336d589d589045d1c56423ffdf3b88a0e19b1f',
         design='All 379 unfitted long LIBERO episodes. Sealed already specified primary and weighting models and independently source-selected direct readouts. Same fixed or causally learned two calls per 20 controls. No selection, teacher observed states.'))
    data.DATA=O/'original';data.DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,_ in enumerate(ex.map(data.acquire_one,rows),1):
            if i%100==0:print('Staged held long episodes',i,flush=True)
    write(O/'data.ready',dict(episodes=len(rows)))

def checkpoints():
    m={}
    for name,sub in [('primary','models'),('frame','weighting/frame'),('chunk','weighting/chunk')]:
        for seed in (11,22,33):
            for level in (300,1800,5400):
                m[f'{name}_{seed}_{level}']=R/sub/f'intention_{seed}_{level}.pt'
    chosen=json.loads((R/'direct/selected.json').read_text())['common_budget']
    for kind in ('intention','command'):m['direct_'+kind]=R/'direct'/f'{kind}_11_{chosen}.pt'
    return m

class Bank:
    @torch.inference_mode()
    def __init__(self,model):
        with np.load(R/'inputs/text_clip.npz') as z:text=torch.tensor(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f'),device='cuda')
        hs=[];acts=[];task=[];episode=[];start=[]
        for r in roster():
            with np.load(O/'original'/f"ep{r['id']}.npz") as z:rgb=torch.tensor(z['rgb'],device='cuda');q=torch.tensor(z['q'],device='cuda');a=torch.tensor(z['a'],device='cuda')
            f=[];w=[]
            for x in rgb.split(96):
                u,v=model.parent.frame_tokens(x[:,0],x[:,1]);f.append(u);w.append(v)
            h=model.parent.encode_tokens(torch.cat(f)[None],torch.cat(w)[None],q[None],torch.cat((torch.zeros_like(a[:1]),a[:-1]))[None],text[r['task']:r['task']+1])[0]
            b=torch.arange(0,len(q)-HORIZON+1,HORIZON,device='cuda')
            ticks=(b[:,None]+torch.arange(-WARM,HORIZON,device='cuda')).clamp_min(0)
            hs.append(h[ticks]);acts.append(a[ticks[:,WARM:]])
            task.extend([r['task']]*len(b));episode.extend([r['id']]*len(b));start.extend(b.cpu().tolist())
        self.h=torch.cat(hs);self.a=torch.cat(acts);self.task=np.array(task);self.episode=np.array(episode);self.start=np.array(start)

@torch.inference_mode()
def score():
    torch.set_num_threads(1)
    paths=checkpoints();write(O/'weight_lock.json',dict(weights={k:sha(p)for k,p in paths.items()},source_selected=json.loads((R/'direct/selected.json').read_text()),predeclared=sha(O/'predeclared.json')))
    teacher=IntentMotor.load(paths['primary_11_5400'])
    bank=Bank(teacher);cuts=[]
    for i in range(0,len(bank.a),64):
        _,_,s,*_=predictions(teacher,bank.h[i:i+64]);cuts.append(chosen(s,teacher.threshold))
    cuts=torch.cat(cuts)
    summary={};pack={'task':bank.task,'episode':bank.episode,'begin':bank.start,'pinned_cut':(cuts+FIRST).cpu().numpy()}
    for name,p in paths.items():
        direct=name.startswith('direct')
        if direct:
            ck=torch.load(p,weights_only=True,map_location='cpu');m=DirectMotor(ck['kind']).cuda().eval();m.load_state_dict(ck['state'])
        else:m=IntentMotor.load(p)
        accum={}
        for i in range(0,len(bank.a),64):
            x=bank.h[i:i+64];a=bank.a[i:i+64]
            if direct:
                yy,s=direct_predict(m,x);output={m.kind:yy}
            else:
                c,y,s,*_=predictions(m,x);output={'command':c,'intention':y}
            cut=cuts[i:i+len(a)] if name.startswith(('frame','chunk')) else chosen(s,m.threshold)
            for kind,y in output.items():
                y=m.native(y)
                for schedule,cc in [('fixed',torch.full_like(cut,10-FIRST)),('pinned' if name.startswith(('frame','chunk')) else 'geometry',cut)]:
                    errors=torch.stack([segments((y[...,:6]-a[:,None,:,:6]).abs().mean(-1)),segments(((y[...,6]>0)!=(a[:,None,:,6]>0)).float())],-1)
                    key=f'{kind}_{schedule}'
                    accum.setdefault(key,[]).append(errors[torch.arange(len(x),device='cuda'),cc].cpu().numpy())
        summary[name]={}
        for key,value in accum.items():
            values=np.concatenate(value);pack[name+'_'+key]=values
            per={str(t):values[bank.task==t].mean(0).tolist() for t in np.unique(bank.task)}
            summary[name][key]=dict(per_task=per,mean=np.mean(list(per.values()),axis=0).tolist())
        print('Scored locked',name,flush=True)
    np.savez_compressed(O/'errors.npz',**pack)
    write(O/'scores.json',dict(episodes=379,blocks=len(bank.h),tasks=10,summary=summary))
    write(O/'verified.json',dict(episodes=379,blocks=len(bank.h),models=len(paths),lock=sha(O/'weight_lock.json'),errors=sha(O/'errors.npz'),scores=sha(O/'scores.json')))

if __name__=='__main__':
    import sys
    {'acquire':download,'score':score}[sys.argv[1]]()
