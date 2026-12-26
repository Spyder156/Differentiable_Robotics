"""Isolate recurrent hidden width at fixed visual width in corrected fixed-ten motors."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fit import ROOT,Policy,Bank,tensor,macro,hashfile
from correct import ARMS,eval_full,sequence

OUT=ROOT/'hidden_width'


class WidthPolicy(Policy):
    def __init__(self,mode,hidden):
        super().__init__(mode,128)
        if hidden!=96:
            self.temporal=nn.GRU(224,hidden,batch_first=True)
            self.plan=nn.Sequential(nn.Linear(hidden+128,96),nn.GELU(),nn.Linear(96,128))
            self.motor=nn.Sequential(nn.Linear(hidden+256+48+1,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,7))


def run(stage):
    spec=json.loads((ROOT/'design.json').read_text());OUT.mkdir(exist_ok=True)
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    b=Bank(spec['splits']['train' if stage=='fit' else 'unseen'])
    if stage=='fit':
        v=Bank(spec['splits']['validation'])
        (OUT/'design.json').write_text(json.dumps(dict(source=hashfile(ROOT/'correction/design.json'),code=hashfile(Path(__file__)),z=128,h=[48,96,192],seeds=[11,22,33],arms=ARMS,steps=500,matched_96='Reuse exact original corrected no-previous models and records, same source batches, loss and optimizer.',status='Secondary analysis on an already studied test cohort.')))
    else:lock=json.loads((OUT/'lock.json').read_text())
    for seed in (11,22,33):
        for src,mode in ARMS:
            base=ROOT/'correction/no_previous'/f'{src}_{mode}_128_{seed}.pt';ck=torch.load(base,map_location='cuda',weights_only=True);n=ck['norm']
            for hidden in (48,96,192):
                p=OUT/f'{src}_{mode}_h{hidden}_{seed}.pt'
                if hidden==96:
                    if not p.exists():os.link(base,p)
                    if stage=='test':
                        assert hashfile(p)==lock[p.name]
                        if not p.with_suffix('.json').exists():os.link(base.with_suffix('.json'),p.with_suffix('.json'))
                    continue
                torch.manual_seed(seed);net=WidthPolicy(mode,hidden).cuda()
                if stage=='fit':
                    if p.exists():continue
                    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003);draw=torch.Generator(device='cuda').manual_seed(seed+400)
                    for s in range(500):
                        i=torch.randint(len(b.starts),(32,),generator=draw,device='cuda');idx=b.starts[i,None]+torch.arange(30,device='cuda')
                        x,q,_=b.input(idx,src,n);a=(b.arr['a'][idx]-n['am'])/n['as']
                        y,d,g=sequence(net,x,q,text[b.tasks[i]],n,'no_previous')
                        loss=F.smooth_l1_loss(y,a)+.1*F.smooth_l1_loss(d,g.detach());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    net.eval();rows,delta=eval_full(net,v,src,n,text,'no_previous');tmp=p.with_suffix('.part')
                    torch.save(dict(weights=net.state_dict(),norm=n,mode=mode,source=src,width=128,hidden=hidden,seed=seed,validation_mae=macro(rows),validation_stream_max=delta),tmp);tmp.rename(p);print(p.stem,macro(rows),flush=True)
                else:
                    assert hashfile(p)==lock[p.name];net.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['weights']);net.eval()
                    rows,delta=eval_full(net,b,src,n,text,'no_previous');p.with_suffix('.json').write_text(json.dumps(dict(rows=rows,macro=macro(rows),stream_parity_max=delta)))
    if stage=='fit':
        paths=list(OUT.glob('*.pt'));assert len(paths)==27
        (OUT/'lock.json').write_text(json.dumps({p.name:hashfile(p) for p in paths}))
    else:
        scores={};diff={};ix=np.random.default_rng(45271).integers(0,10,(10000,10))
        for src,mode in ARMS:
            curves={}
            for h in (48,96,192):
                a=[]
                for seed in (11,22,33):
                    x=np.array(json.loads((OUT/f'{src}_{mode}_h{h}_{seed}.json').read_text())['rows']);a.append([x[x[:,1]==t,3:].mean() for t in np.unique(x[:,1])])
                curves[h]=np.mean(a,0);scores[f'{src}_{mode}_{h}']=curves[h].mean()
            for h in (48,192):
                delta=curves[h]-curves[96];diff[f'{src}_{mode}_{h}_minus_96']=dict(mean=delta.mean(),interval=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist())
        (OUT/'summary.json').write_text(json.dumps(dict(scores=scores,contrasts=diff),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','test']);a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');run(a.stage)

