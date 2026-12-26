import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import ChunkMotor,K

ROOT=Path('/dev/shm/dec27_motor')
CACHE=Path('/workspace/aktok/multichunk/cache')
KINDS=('act','destination','hybrid')
SEEDS=(11,22)


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def data(rows):
    fields={k:[] for k in ('z','q','a','beg','end')};offset=0
    for row in rows:
        with np.load(CACHE/'episodes'/row['file']) as f:
            n=len(f['a'])
            for k in ('z','q','a'):fields[k].append(f[k])
            fields['beg'].append(np.full(n,offset));fields['end'].append(np.full(n,offset+n-1));offset+=n
    return {k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in fields.items()}


def sample(d,t):
    beg=d['beg'][t,None];end=d['end'][t,None]
    hist=torch.maximum(t[:,None]+torch.arange(-5,1,device='cuda'),beg)
    steps=t[:,None]+torch.arange(K,device='cuda')
    idx=torch.minimum(steps,end)
    def prev(i):return d['a'][(i-1).clamp_min(0)]*(i>beg)[:,:,None]
    return (d['z'][hist].float(),d['q'][hist],prev(hist)),(d['z'][idx].float(),d['q'][idx],prev(idx)),d['a'][idx],steps<=end


def loss(net,d,t,h,train):
    hist,now,raw,valid=sample(d,t);target=(raw-net.am)/getattr(net,'as')
    seq,move,kl=net.predict(*hist,h,target if train else None,valid)
    if net.kind=='destination':
        seq=net.feedback_action(move,hist[0][:,-1],*now,torch.arange(K,device='cuda').expand(len(t),-1))
    action=((seq-target).abs().mean(-1)*valid).sum()/valid.sum()
    dest=now[0][torch.arange(len(t),device='cuda'),h]-hist[0][:,-1]
    extra=0 if net.kind=='act' else F.smooth_l1_loss(move,dest)
    return action+.025*kl+extra,action


def run():
    torch.set_float32_matmul_precision('high')
    spec=json.loads((CACHE/'manifest.json').read_text())['splits']
    banks={k:data(rows) for k,rows in spec.items()}
    ck=ROOT/'models';ck.mkdir(exist_ok=True)
    for seed in SEEDS:
        for kind in KINDS:
            tag=f'{kind}_{seed}'
            if (ck/(tag+'.json')).exists():continue
            torch.manual_seed(seed);net=ChunkMotor(kind).cuda();d=banks['train']
            for key in ('q','a'):
                getattr(net,key+'m').copy_(d[key].mean(0));getattr(net,key+'s').copy_(d[key].std(0).clamp_min(.005))
            opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
            gen=torch.Generator(device='cuda').manual_seed(seed+392);snap={}
            best=float('inf');path=ck/(tag+'.pt')
            def evaluate(name):
                net.eval();b=banks[name];vals=[]
                with torch.no_grad():
                    for t in torch.arange(0,len(b['a']),23,device='cuda').split(96):
                        _,v=loss(net,b,t,torch.full_like(t,10),False);vals.append((len(t),float(v)))
                return sum(n*v for n,v in vals)/sum(n for n,v in vals)
            for step in range(1,1801):
                net.train()
                t=torch.randint(len(d['a']),(64,),device='cuda',generator=gen);h=5+5*torch.randint(3,t.shape,device='cuda',generator=gen)
                v,_=loss(net,d,t,h,True);opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
                if step in (900,1800):
                    score=evaluate('validation');snap[step]=score
                    if score<best:
                        best=score;torch.save(net.state_dict(),path)
                if step%300==0:print(tag,step,float(v),flush=True)
            net.load_state_dict(torch.load(path,weights_only=True));record=dict(seed=seed,kind=kind,model=digest(path),source=digest(Path(__file__).with_name('model.py')),split=digest(CACHE/'manifest.json'),updates=1800,validation=snap,unseen_l1_normalized=evaluate('unseen'),params=sum(p.numel() for p in net.parameters()))
            (ck/(tag+'.part')).write_text(json.dumps(record));(ck/(tag+'.part')).replace(ck/(tag+'.json'))
            print('LOCK',record,flush=True)


if __name__=='__main__':run()
