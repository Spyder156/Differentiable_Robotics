"""Export actual camera/history/action timelines; source only for the display basis."""
from collections import defaultdict
import json
import numpy as np
import torch
from train import R,write,sha
from model import IntentMotor,Policy

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    out=R/'training_examples';out.mkdir(exist_ok=True)
    ck=R/'models/intention_11_5400.pt';m=IntentMotor.load(ck)
    design=json.loads((R/'inputs/design.json').read_text())['splits']
    rng=np.random.default_rng(31);rows=[]
    for idx in rng.permutation(len(design['train']))[:160]:
        r=design['train'][idx]
        with np.load(R/'features'/f"ep{r['id']}.npz") as z:h=torch.tensor(z['h'][None],device='cuda')
        rows.append(m.mix(h)[0,::3].cpu().numpy())
    pts=np.concatenate(rows);mu=pts.mean(0);_,s,basis=np.linalg.svd(pts-mu,full_matrices=False);basis=basis[:3]
    labels=json.loads((R/'inputs/tasks.json').read_text())
    chosen=[]
    for task in (10,18,24,31):
        eps=[r for r in design['validation'] if r['task']==task]
        chosen.append(min(eps,key=lambda r:r['id']))
    reports=[]
    for r in chosen:
        eid=r['id']
        with np.load(R/'original'/f'ep{eid}.npz') as z:rgb=z['rgb'];a=z['a']
        with np.load(R/'features'/f'ep{eid}.npz') as z:raw=torch.tensor(z['h'],device='cuda')
        p=Policy(m,schedule='geometry')
        tr=defaultdict(list)
        for i,h in enumerate(raw):
            y,info=p.step_base(h,i)
            tr['intention'].append(y);tr['command'].append(info['plan'][info['age']])
            tr['starts'].append(info['start']);tr['age'].append(info['age'])
            tr['turn'].append(info['score'] if info['score'] is not None else np.nan)
            tr['observed'].append((info['observed']-mu)@basis.T);tr['token'].append((info['token']-mu)@basis.T)
        path=out/f'ep{eid}.npz';np.savez_compressed(path,rgb=rgb,expert=a,**{k:np.asarray(v) for k,v in tr.items()})
        reports.append(dict(id=eid,task=r['task'],instruction=labels[str(r['task'])],controls=len(a),artifact=sha(path)))
    write(out/'complete.json',dict(weights=sha(ck),examples=reports,training_basis_rows=len(pts),explained=(s[:3]**2/(s**2).sum()).tolist(),threshold=float(m.threshold)))
if __name__=='__main__':main()
