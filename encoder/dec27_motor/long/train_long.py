"""Extend matched optimizer trajectories while protecting all original validation winners."""
from pathlib import Path
import json
import torch
from model import ChunkMotor
from train import data,loss,CACHE,ROOT,SEEDS,digest,KINDS,sample
from torch.nn import functional as F

OUT=Path('/dev/shm/dec27_motor_long')


def drop_loss(net,d,t,h,gen):
    hist,now,raw,valid=sample(d,t)
    keep=(torch.rand((len(t),1,1),generator=gen,device='cuda')>=.6)
    hist=(hist[0],hist[1],hist[2]*keep);now=(now[0],now[1],now[2]*keep)
    target=(raw-net.am)/getattr(net,'as');_,move,kl=net.predict(*hist,h,target,valid)
    age=torch.arange(raw.shape[1],device=t.device).expand(len(t),-1)
    seq=net.feedback_action(move,hist[0][:,-1],*now,age)
    goal=now[0][torch.arange(len(t),device=t.device),h]-hist[0][:,-1]
    return (((seq-target).abs().mean(-1)*valid).sum()/valid.sum()+.025*kl+F.smooth_l1_loss(move,goal))


def run():
    torch.set_float32_matmul_precision('high')
    cfg=json.loads((CACHE/'manifest.json').read_text())['splits'];banks={k:data(v) for k,v in cfg.items()}
    ck=OUT/'models';ck.mkdir(exist_ok=True)
    for seed in SEEDS:
        for label in (*KINDS,'destdrop'):
            tag=f'{label}_{seed}';receipt=ck/(tag+'.json')
            if receipt.exists():continue
            kind='destination' if label=='destdrop' else label
            torch.manual_seed(seed);net=ChunkMotor(kind).cuda();d=banks['train']
            for k in ('q','a'):
                getattr(net,k+'m').copy_(d[k].mean(0));getattr(net,k+'s').copy_(d[k].std(0).clamp_min(.005))
            opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
            gen=torch.Generator(device='cuda').manual_seed(seed+392)
            maskgen=torch.Generator(device='cuda').manual_seed(seed+4392)
            weight=ck/(tag+'.pt');best=float('inf');scores={};winner=None;early={}
            def evaluate(name):
                net.eval();b=banks[name];num=0.;den=0
                with torch.no_grad():
                    for t in torch.arange(0,len(b['a']),23,device='cuda').split(96):
                        _,v=loss(net,b,t,torch.full_like(t,10),False);num+=float(v)*len(t);den+=len(t)
                return num/den
            if label!='destdrop':
                base=ROOT/'models'/f'{kind}_{seed}.json';old=json.loads(base.read_text())
                winner=min(old['validation'],key=old['validation'].get);best=old['validation'][winner]
                weight.write_bytes(base.with_suffix('.pt').read_bytes());winner='original_'+winner
            for step in range(1,9001):
                net.train();t=torch.randint(len(d['a']),(64,),generator=gen,device='cuda');h=5+5*torch.randint(3,t.shape,generator=gen,device='cuda')
                v=drop_loss(net,d,t,h,maskgen) if label=='destdrop' else loss(net,d,t,h,True)[0]
                opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
                if step in [900,1800,3600,5400,7200,9000]:
                    score=evaluate('validation');scores[step]=score
                    if step<=1800 and label!='destdrop':early[step]=score-old['validation'][str(step)]
                    if (label=='destdrop' or step>1800) and score<best:
                        best=score;winner=step;torch.save(net.state_dict(),weight)
                    print(tag,step,'validation',score,'selected',winner,flush=True)
            net.load_state_dict(torch.load(weight,weights_only=True));record=dict(seed=seed,kind=kind,label=label,selected=winner,
                updates=9000,examples=576000,validation=scores,early_reproduction_l1_delta=early,source=digest(Path(__file__).with_name('model.py')),
                model=digest(weight),split=digest(CACHE/'manifest.json'),unseen_l1_normalized=evaluate('unseen'))
            tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(record));tmp.replace(receipt);print('sealed',tag,flush=True)


if __name__=='__main__':run()
