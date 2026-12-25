"""Train plan-aware timing rules on source motor costs, then score the locked ensembles."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import PredictiveToken


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def batches(donor,rows,device):
    entries=[]
    for r in rows:
        key=r['name']+'.npz'
        with np.load(donor/'windows'/key) as w,np.load(donor/'costs'/key) as c:
            entries.append((w['z'][:26],w['q'][:26],w['prev'][:26],c['plans'][0],w['action'][:10],c['cost']))
    return tuple(torch.as_tensor(np.stack(x),device=device,dtype=torch.float32) for x in zip(*entries))


def duration(logits):
    return F.pad(logits>=0,(0,1),value=True).int().argmax(1)


def calibration(model,val):
    z,q,prev,p,_,cost=val
    with torch.no_grad():logits=model.logits(z,q,prev,p)
    i=torch.arange(len(cost),device=cost.device)
    options=[]
    for threshold in (-1.,-.5,0.,.5,1.):
        sel=duration(logits-threshold)
        options.append((float(cost[i,sel].mean()),abs(float(sel.float().mean())-2),abs(threshold),threshold))
    return min(options)


def seal(root,donor):
    original=json.loads((donor/'protocol.json').read_text())
    p=dict(modes=original['modes'],native_panel=original['native_panel'],cost_source=sha(donor/'protocol.json'),
        design=sha(root/'code/README.md'),model=sha(root/'code/model.py'),fitting=sha(Path(__file__)),
        weights=sha(root/'pretrained.pt'),seeds=[11,22,33],updates=250,checkpoints=[50,125,250])
    code=json.dumps(p,sort_keys=True)
    path=root/'protocol.json'
    if path.exists() and path.read_text()!=code:raise ValueError('Predictive tokenizer protocol drift')
    path.write_text(code)


def load_heads(root):
    locks=json.loads((root/'heads/lock.json').read_text());bank={}
    for mode in ('geometry','free'):
        nets=[]
        for seed in (11,22,33):
            path=root/'heads'/f'{mode}_{seed}.pt'
            if sha(path)!=locks['heads'][path.name]:raise ValueError('Predictive head changed')
            model=PredictiveToken(mode).cuda().eval();ck=torch.load(path,map_location='cuda',weights_only=True)
            model.load_state_dict(ck['weights']);nets.append((model,ck['threshold']))
        bank[mode]=nets
    return bank


def fit(root,donor):
    protocol=json.loads((donor/'protocol.json').read_text())
    out=root/'heads';out.mkdir(exist_ok=True)
    tr=batches(donor,[r for r in protocol['windows'] if r['split']=='train'],'cuda')
    val=batches(donor,[r for r in protocol['windows'] if r['split']=='calibration'],'cuda')
    costs=tr[-1];scale=(costs.amax(1)-costs.amin(1)).median().clamp_min(.003)
    starts=torch.load(root/'pretrained.pt',map_location='cuda',weights_only=True);locks={}
    for mode in ('geometry','free'):
        for seed in (11,22,33):
            torch.manual_seed(seed);net=PredictiveToken(mode).cuda();net.load_state_dict(starts)
            opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.003);best=None
            path=out/f'{mode}_{seed}.pt'
            for i in range(1,251):
                ids=torch.randint(len(costs),(48,),device='cuda')
                z,q,prev,plan,expert,cost=(v[ids] for v in tr)
                y=(cost-cost.min(1,keepdim=True).values)/scale
                h=F.pad(net.logits(z,q,prev,plan).sigmoid(),(0,1),value=1)
                prob=h*F.pad(1-h[:,:-1],(1,0),value=1).cumprod(1)
                utility=(prob*y).sum(1).mean()-.15*((-y/.45).softmax(1)*prob.clamp_min(1e-8).log()).sum(1).mean()
                loss=utility+.20*net.auxiliary(z,q,prev,expert)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if i in (50,125,250):
                    score=calibration(net,val)
                    if best is None or score<best:
                        best=score;torch.save(dict(weights=net.state_dict(),threshold=score[-1],step=i),path)
            locks[path.name]=sha(path);print(mode,seed,best,flush=True)
    (out/'lock.json').write_text(json.dumps(dict(heads=locks,protocol=sha(root/'protocol.json'),source=len(tr[0]),calibration=len(val[0])),indent=2))


@torch.no_grad()
def evaluate(root,donor):
    rows=json.loads((donor/'protocol.json').read_text())['windows'];test=[r for r in rows if r['split']=='test']
    z,q,prev,plan,expert,cost=batches(donor,test,'cuda')
    source=[r for r in rows if r['split']=='train']
    # The plan transplant is specified by source row order, independent of test costs.
    swapped=batches(donor,source[:len(test)],'cuda')[3]
    bank=load_heads(root);report={}
    offline=json.loads((donor/'heads/test.json').read_text())
    for mode,nets in bank.items():
        def choose(p):
            logits=torch.stack([net.logits(z,q,prev,p)-c for net,c in nets]).mean(0)
            return duration(logits)
        sel=choose(plan);alternate=choose(swapped)
        diff=0.
        for net,cut in nets:
            full=net.logits(z,q,prev,plan)
            for age in range(6,10):
                vals=[tensor[:,:16+age] for tensor in (z,q,prev)]
                partial=net.scores(*vals,plan)[:,-1]+.55*(age-8)
                diff=max(diff,float((full[:,age-6]-partial).abs().max()))
        if diff>1.e-4:raise ValueError('Prefix parity failed')
        i=torch.arange(len(sel),device='cuda');base=offline[mode]
        if base['keys']!=[r['name'] for r in test]:raise ValueError('Unpaired incumbent windows')
        incumbent=torch.as_tensor(base['choices'],device='cuda')
        def contrast(ref):
            delta=(cost[i,sel]-cost[i,ref]).cpu().numpy()
            means=np.array([delta[[j for j,r in enumerate(test) if r['task']==t]].mean() for t in sorted({r['task'] for r in test})])
            draws=np.random.default_rng(251225).choice(means,(6000,len(means))).mean(1)
            return dict(task_mean=float(means.mean()),task_95=np.quantile(draws,[.025,.975]).tolist())
        report[mode]=dict(n=len(sel),selected=float(cost[i,sel].mean()),fixed8=float(cost[:,2].mean()),
            oracle=float(cost.min(1).values.mean()),incumbent=float(cost[i,incumbent].mean()),
            versus_fixed=contrast(torch.full_like(sel,2)),versus_incumbent=contrast(incumbent),prefix_error=diff,
            swapped_cost=float(cost[i,alternate].mean()),swapped_changed=int((alternate!=sel).sum()),choices=sel.tolist(),
            durations=torch.bincount(sel,minlength=5).tolist(),keys=base['keys'])
    (root/'heads/test.json').write_text(json.dumps(report,indent=2))
    print({m:(r['selected'],r['incumbent'],r['swapped_changed']) for m,r in report.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('donor',type=Path);p.add_argument('stage',choices=['seal','fit','evaluate'])
    a=p.parse_args();{'seal':seal,'fit':fit,'evaluate':evaluate}[a.stage](a.root,a.donor)
