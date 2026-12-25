"""Verify the deployed single-history cut against batched and double-precision calculations."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from fit import Head,choice,load_data,summaries


@torch.no_grad()
def audit(root):
    proto=json.loads((root/'protocol.json').read_text());lock=json.loads((root/'heads/lock.json').read_text())
    if hashlib.sha256((root/'code/fit.py').read_bytes()).hexdigest()!=lock['fit']:
        raise ValueError('Original training/reporting source changed')
    source,rows=load_data(root,proto,'test','cuda');cpu=tuple(v.cpu().double() for v in source)
    proof={};report={}
    for mode in ('geometry','free'):
        reference=[];native=[];batched=[];proof[mode]={}
        for seed in (11,22,33):
            p=root/'heads'/f'{mode}_{seed}.pt'
            if hashlib.sha256(p.read_bytes()).hexdigest()!=lock['heads'][p.name]['sha256']:raise ValueError('Weights changed')
            ck=torch.load(p,map_location='cpu',weights_only=True);cut=ck['threshold']
            net=Head(mode).cuda().eval();net.load_state_dict(ck['weights'])
            full=net.logits(*source[:3])-cut
            individual=[]
            for i in range(len(rows)):
                values=[]
                for age in range(6,10):
                    seq=[v[i:i+1,:16+age] for v in source[:3]]
                    values.append(net.scores(*seq)[0,-1]+.55*(age-8)-cut)
                individual.append(torch.stack(values))
            single=torch.stack(individual)
            double=Head(mode).double().eval();double.load_state_dict(ck['weights'])
            double_all=double.logits(*cpu[:3])-cut
            double_causal=torch.stack([double.scores(*[v[:,:16+d] for v in cpu[:3]])[:,-1]+.55*(d-8)-cut for d in range(6,10)],1)
            gap=float((double_all-double_causal).abs().max())
            if gap>1.e-6:raise ValueError('Causality check failed in double precision')
            proof[mode][str(seed)]=dict(cpu64_max_prefix_gap=gap,native_gpu_max_gap=float((full-single).abs().max()),
                    individual_cut_disagreements=int((choice(full)!=choice(single)).sum()))
            reference.append((double,cut));native.append(single);batched.append(full)
        rec=summaries(reference,cpu,rows)
        selected=choice(torch.stack(native).mean(0)).tolist()
        if selected!=rec['choices'] or selected!=choice(torch.stack(batched).mean(0)).tolist():
            raise ValueError('Deployed ensemble selects different cuts')
        rec['single_prefix_ensemble_matches']=True;report[mode]=rec
    for name,obj in [('prefix_audit',proof),('test',report)]:
        p=root/'heads'/(name+'.json');tmp=p.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
    print('Verified single native prefixes, locked weights and double-precision causality.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();audit(a.root)
