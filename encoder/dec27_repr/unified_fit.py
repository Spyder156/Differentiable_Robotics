"""Source-only fits with identical corrected inputs and equal optimizer budgets."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from unified_model import UnifiedPolicy
from fit import ROOT,Bank,tensor,hashfile,macro

OUT=ROOT/'unified'
ARMS=[('two_stage','fixed'),('two_stage','dense'),('single','fixed'),('single','dense'),('teacher','dense'),('distilled','dense')]


def construct(a,c):
    return UnifiedPolicy('two_stage' if a=='two_stage' else 'single',c,a=='teacher').cuda()


@torch.no_grad()
def evaluate(net,b,src,n,txt):
    rows=[]
    for j in range(0,len(b.bounds),4):
        group=b.bounds[j:j+4];lens=np.array([t//10*10 for _,t,_,_ in group]);t=lens.max()
        inds=tensor(np.array([st for st,_,_,_ in group])[:,None]+np.minimum(np.arange(t)[None],lens[:,None]-1))
        x,q,_=b.input(inds,src,n);lab=txt[[v[2] for v in group]];y=net(x,q,lab)[0]
        # Offline teacher must never read beyond the valid demonstration (padding
        # repeats the terminal observation). Evaluate teacher singly instead.
        if net.future:
            verify=[net(x[i:i+1,:l],q[i:i+1,:l],lab[i:i+1])[0][0] for i,l in enumerate(lens)]
        target=(b.arr['a'][inds]-n['am'])/n['as']
        for i,(_,_,k,e) in enumerate(group):
            l=lens[i];oi=verify[i] if net.future else y[i,:l];err=(oi-target[i,:l]).abs().mean(0)
            rows.append([e,k,int(l),*err.tolist()])
    return rows


def run(stage,src):
    out=OUT/src;out.mkdir(exist_ok=True,parents=True);spec=json.loads((ROOT/'design.json').read_text())
    n=torch.load(ROOT/'correction/no_previous'/f'{src}_transfer_128_11.pt',map_location='cuda',weights_only=True)['norm']
    with np.load('/workspace/aktok/text_clip.npz') as f:txt=tensor(((f['tokens']*f['mask'][:,:,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    b=Bank(spec['splits']['train' if stage=='fit' else 'unseen'])
    if stage=='fit':
        val=Bank(spec['splits']['validation'])
        (out/'design.json').write_text(json.dumps(dict(arms=ARMS,steps=500,seeds=[11,22,33],source=src,data=hashfile(ROOT/'design.json'),model=hashfile(Path(__file__).with_name('unified_model.py')),fit=hashfile(Path(__file__)),distill='Corresponding seed, source-only bidirectional teacher. Loss = normal imitation + .4 teacher command imitation + .1 normalized hidden state MSE. Teacher has five previous/four future frames; causal student nine previous. Report offline upper bound separately.',runtime='Dense has no ten-tick age, destination target, carry or forced launch; ten-tick grid is used only to construct matched training/test samples. One-pass uses 5 modality tokens per frame and a 10-frame causal attention window; two-stage uses current frame attention then GRU.')))
    else:lock=json.loads((out/'lock.json').read_text())
    for seed in [11,22,33]:
        for arch,clock in ARMS:
            p=out/f'{arch}_{clock}_{seed}.pt'
            if stage=='fit' and p.exists():continue
            torch.manual_seed(seed);net=construct(arch,clock)
            if stage=='fit':
                teacher=None
                if arch=='distilled':
                    teacher=construct('teacher','dense').eval()
                    teacher.load_state_dict(torch.load(out/f'teacher_dense_{seed}.pt',weights_only=True)['weights'])
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003);draw=torch.Generator(device='cuda').manual_seed(seed+400)
                for step in range(500):
                    i=torch.randint(len(b.starts),(32,),device='cuda',generator=draw);idx=b.starts[i,None]+torch.arange(30,device='cuda')
                    x,q,_=b.input(idx,src,n);target=(b.arr['a'][idx]-n['am'])/n['as'];text=txt[b.tasks[i]]
                    y,d,g,h=net(x,q,text);loss=F.smooth_l1_loss(y,target)
                    if d is not None:loss=loss+.1*F.smooth_l1_loss(d,g.detach())
                    if teacher is not None:
                        with torch.no_grad():yt,_,_,ht=teacher(x,q,text)
                        loss=loss+.4*F.smooth_l1_loss(y,yt)+.1*F.mse_loss(F.normalize(h,dim=-1),F.normalize(ht,dim=-1))
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                net.eval();rows=evaluate(net,val,src,n,txt);tmp=p.with_suffix('.part')
                torch.save(dict(weights=net.state_dict(),source=src,architecture=arch,clock=clock,seed=seed,norm=n,validation=macro(rows),params=sum(v.numel() for v in net.parameters())),tmp);tmp.rename(p);print(src,p.stem,macro(rows),flush=True)
            else:
                assert hashfile(p)==lock[p.name];net.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['weights']);net.eval()
                rows=evaluate(net,b,src,n,txt);p.with_suffix('.json').write_text(json.dumps(dict(macro=macro(rows),rows=rows)))
    if stage=='fit':
        files=list(out.glob('*.pt'));assert len(files)==18
        (out/'lock.json').write_text(json.dumps({p.name:hashfile(p) for p in files}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','test']);p.add_argument('source',choices=['raw','inertia']);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');run(a.stage,a.source)

