"""Score frozen plan-aware ensembles on the same single-history inference path as deployment."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from fit import batches,duration,load_heads,sha
from model import PredictiveToken


@torch.no_grad()
def evaluate(root,donor):
    design=json.loads((root/'protocol.json').read_text())
    if sha(root/'code/fit.py')!=design['fitting'] or sha(root/'code/model.py')!=design['model']:
        raise ValueError('Original training model or fitting code differs')
    rows=json.loads((donor/'protocol.json').read_text())['windows']
    test=[r for r in rows if r['split']=='test'];source=[r for r in rows if r['split']=='train']
    z,q,prev,plan,expert,cost=batches(donor,test,'cuda')
    swapped=batches(donor,source[:len(test)],'cuda')[3]
    original=json.loads((donor/'heads/test.json').read_text())
    bank=load_heads(root);result={};proof={}
    for mode,nets in bank.items():
        def single(net,cut,p,views):
            obs=views
            return torch.stack([torch.stack([net.scores(*[v[i:i+1,:16+age] for v in obs],p[i:i+1])[0,-1]+.55*(age-8)-cut
                        for age in range(6,10)]) for i in range(len(p))])
        all_logits=[];swapped_logits=[];full_logits=[];doubles=[];details=[]
        for net,cut in nets:
            inputs=(z,q,prev)
            full=net.logits(*inputs,plan)-cut
            native=single(net,cut,plan,inputs)
            other=single(net,cut,swapped,inputs)
            double=PredictiveToken(mode).double().eval();double.load_state_dict(net.state_dict())
            a=[v.cpu().double() for v in inputs];p=plan.cpu().double()
            double_full=double.logits(*a,p)-cut
            double_prefix=torch.stack([double.scores(*[v[:,:16+d] for v in a],p)[:,-1]+.55*(d-8)-cut for d in range(6,10)],1)
            gap=float((double_prefix-double_full).abs().max())
            if gap>1.e-6:raise ValueError('Double-precision prefix causality check failed')
            details.append(dict(float32_single_max_gap=float((native-full).abs().max()),float64_prefix_max_gap=gap,
                    individual_cut_changes=int((duration(native)!=duration(full)).sum())))
            all_logits.append(native);swapped_logits.append(other);full_logits.append(full);doubles.append(double_prefix)
        choose=lambda values:duration(torch.stack(values).mean(0))
        sel=choose(all_logits);alt=choose(swapped_logits)
        full=choose(full_logits);double=choose(doubles)
        proof[mode]=dict(seeds=details,float32_batch_cut_changes=int((sel!=full).sum()),float64_cut_changes=int((sel.cpu()!=double).sum()))
        ref=original[mode]
        if ref['keys']!=[r['name'] for r in test]:raise ValueError('Unpaired incumbent windows')
        i=torch.arange(len(sel),device='cuda');base=torch.tensor(ref['choices'],device='cuda')
        def compare(other):
            delta=(cost[i,sel]-cost[i,other]).cpu().numpy()
            means=np.array([delta[[j for j,r in enumerate(test) if t==r['task']]].mean() for t in sorted({r['task'] for r in test})])
            draws=np.random.default_rng(251225).choice(means,(6000,len(means))).mean(1)
            return dict(task_mean=float(means.mean()),task_95=np.quantile(draws,[.025,.975]).tolist())
        result[mode]=dict(n=len(sel),selected=float(cost[i,sel].mean()),fixed8=float(cost[:,2].mean()),oracle=float(cost.min(1).values.mean()),
            incumbent=float(cost[i,base].mean()),versus_fixed=compare(torch.full_like(sel,2)),versus_incumbent=compare(base),
            swapped_cost=float(cost[i,alt].mean()),swapped_changed=int((alt!=sel).sum()),choices=sel.tolist(),durations=torch.bincount(sel,minlength=5).tolist(),
            keys=ref['keys'],inference='Single prefix, matched to native per-control inference')
    for name,obj in [('prefix_audit',proof),('test',result)]:
        p=root/'heads'/(name+'.json');temp=p.with_suffix('.part');temp.write_text(json.dumps(obj,indent=2));temp.replace(p)
    print(proof,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('donor',type=Path)
    a=p.parse_args();evaluate(a.root,a.donor)
