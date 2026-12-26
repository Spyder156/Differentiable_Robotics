"""Matched budget fixed-clock action models. All testing follows source checkpoint locks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import torch
from torch.nn import functional as F
from model import Policy

ROOT=Path('/dev/shm/dec27_repr')
MODES=[(src,mode,w) for src in ['raw','ema','inertia'] for mode,w in [('pooled',128),('spatial',128),('transfer',128),('transfer',32)]]
SEEDS=[11,22,33]


def tensor(a):return torch.as_tensor(a,device='cuda')
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()


class Bank:
    def __init__(self,rows):
        streams=[[] for _ in range(6)];starts=[];tasks=[];ids=[];offset=0;self.bounds=[]
        for row in rows:
            with np.load(ROOT/'episodes'/row['file']) as data:
                r,i,q,a=[data[k] for k in ('raw','inertia','q','a')]
            ema=lfilter([.25],[1.,-.75],r.astype('float32'),axis=0,zi=.75*r[:1].astype('float32'))[0].astype('float16')
            prev=np.concatenate((np.zeros_like(a[:1]),a[:-1]));self.bounds.append((offset,len(a),row['task'],row['id']))
            for dst,arr in zip(streams,[r,ema,i,q,prev,a]):dst.append(arr)
            for t in range(0,len(a)-29,10):starts.append(offset+t);tasks.append(row['task']);ids.append(row['id'])
            offset+=len(a)
        self.arr={k:tensor(np.concatenate(v)) for k,v in zip(['raw','ema','inertia','q','prev','a'],streams)}
        self.starts=tensor(np.array(starts));self.tasks=tensor(np.array(tasks));self.ids=np.array(ids)
    def input(self,where,src,n):
        f=self.arr
        return f[src][where].float(),(f['q'][where]-n['qm'])/n['qs'],(f['prev'][where]-n['am'])/n['as']


def evaluate(net,bank,src,n,text):
    rows=[]
    with torch.no_grad():
        for st,length,task,eid in bank.bounds:
            # Process entire observed episode recurrently without resetting at arbitrary training windows.
            end=(length//10)*10
            ix=torch.arange(st,st+end,device='cuda')[None]
            x,q,prev=bank.input(ix,src,n)
            y,d,goal=net(x,q,prev,text[task:task+1]);ref=(bank.arr['a'][ix]-n['am'])/n['as']
            e=(y-ref).abs().mean((0,1));rows.append([eid,task,end,*e.tolist()])
    return rows


def macro(rows):
    a=np.array(rows);return float(np.mean([a[a[:,1]==t,3:].mean() for t in np.unique(a[:,1])]))


def run(stage,steps):
    spec=json.loads((ROOT/'design.json').read_text());folder=ROOT/'models';folder.mkdir(exist_ok=True);out=ROOT/'out';out.mkdir(exist_ok=True)
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    if stage=='fit':
        bank=Bank(spec['splits']['train']);val=Bank(spec['splits']['validation'])
        norm={key+tag:fun(bank.arr[v],dim=0) for key,v in [('a','a'),('q','q')] for tag,fun in [('m',torch.mean),('s',torch.std)]}
        for k in ['as','qs']:norm[k]=norm[k].clamp_min(.001)
    else:
        bank=Bank(spec['splits']['unseen']);lock=json.loads((ROOT/'fit_lock.json').read_text())
    for seed in SEEDS:
        for src,mode,width in MODES:
            path=folder/f'{src}_{mode}_{width}_{seed}.pt';report=out/(path.stem+'.json')
            if stage=='fit':
                if path.exists():continue
                torch.manual_seed(seed);net=Policy(mode,width).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
                draw=torch.Generator(device='cuda').manual_seed(seed+400)
                for step in range(steps):
                    inds=torch.randint(len(bank.starts),(32,),generator=draw,device='cuda');ix=bank.starts[inds,None]+torch.arange(30,device='cuda')
                    x,q,prev=bank.input(ix,src,norm);y,d,goal=net(x,q,prev,text[bank.tasks[inds]])
                    target=(bank.arr['a'][ix]-norm['am'])/norm['as']
                    loss=F.smooth_l1_loss(y,target)+.1*F.smooth_l1_loss(d,goal.detach())
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                net.eval();v=macro(evaluate(net,val,src,norm,text))
                tmp=path.with_suffix('.part');torch.save(dict(weights=net.state_dict(),norm=norm,mode=mode,source=src,width=width,seed=seed,steps=steps,validation_mae=v),tmp);tmp.replace(path)
                print(path.stem,'validation',v,flush=True)
            else:
                assert hashfile(path)==lock[path.name];ck=torch.load(path,map_location='cuda',weights_only=True);net=Policy(mode,width).cuda();net.load_state_dict(ck['weights']);net.eval()
                rows=evaluate(net,bank,src,ck['norm'],text);report.write_text(json.dumps(dict(macro=macro(rows),rows=rows,validation=ck['validation_mae'])))
    if stage=='fit':
        files=list(folder.glob('*.pt'));assert len(files)==len(MODES)*len(SEEDS)
        (ROOT/'fit_lock.json').write_text(json.dumps({p.name:hashfile(p) for p in files},sort_keys=True))

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=['fit','test']);cli.add_argument('--steps',type=int,default=500);a=cli.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.stage,a.steps)

