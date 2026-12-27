"""Swap the metric on the exact same learned path and hold all nine ACT costs fixed."""
import json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from metric import ROOT,BASE,DATA,ARMS,Model,H,K,scales,permute,atomic,words
from train import Bank
from straight_model import VisualEncoder

@torch.inference_mode()
def evaluate(model,bank,lang):
    rng=np.random.default_rng(11301);off=(rng.random(len(bank.rows))*(bank.length-K+1)).astype(int)
    m=scales(BASE/'data/projections.npz');weights={'white':torch.ones_like(m),'original':m,'permuted':permute(m)}
    probs={k:[] for k in weights};posterior={k:[] for k in weights};risk={k:[] for k in weights};costs=[]
    for ids in np.array_split(np.arange(len(bank.rows)),(len(bank.rows)+15)//16):
        cost,_,path=model(bank.sample(ids,off[ids],lang));vel=path.diff(dim=1);costs.append(cost.cpu().numpy())
        for k,w in weights.items():
            d=vel*w.flatten().to(vel);signal=-F.cosine_similarity(d[:,1:],d[:,:-1],dim=-1,eps=1e-6)
            logits=model.timing.bias+model.timing.gain*F.pad(signal,(2,0));h=logits[:,H-1+6:H-1+14]
            logp=F.pad(F.logsigmoid(-h).cumsum(1),(1,0))+F.pad(F.logsigmoid(h),(0,1));p=logp.exp()
            probs[k].append(p.cpu().numpy());posterior[k].append((logp-cost/.025).softmax(1).cpu().numpy());risk[k].append((p*cost).sum(1).cpu().numpy())
    pr={k:np.concatenate(v) for k,v in probs.items()};po={k:np.concatenate(v) for k,v in posterior.items()};ca=np.concatenate(costs)
    out={}
    for k in pr:
        out[k]=dict(expected_imitation=float(np.concatenate(risk[k]).mean()),mean_phase=float((pr[k]*np.arange(6,15)).sum(1).mean()),
            phase_mass=pr[k].mean(0).tolist(),posterior_phase_mass=po[k].mean(0).tolist(),
            prior_tv_from_original=float(.5*np.abs(pr[k]-pr['original']).sum(1).mean()),
            posterior_tv_from_original=float(.5*np.abs(po[k]-po['original']).sum(1).mean()),
            different_most_probable_split=int(np.sum(pr[k].argmax(1)!=pr['original'].argmax(1))))
    return dict(episodes=len(off),fixed_cost=float(ca[:,4].mean()),best_in_hindsight=float(ca.min(1).mean()),swap=out)
def main():
    while not (ROOT/'fit.complete').exists():time.sleep(15)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    spec=json.loads((DATA/'design.json').read_text())['splits'];text=words(BASE/'data/text_clip.npz')
    enc=VisualEncoder(False).cuda().eval();enc.load_state_dict(torch.load(BASE/'encoders/predictive.pt',weights_only=True)['encoder'])
    banks={s:Bank(spec[s],enc) for s in ('validation','unseen')};out={}
    for seed in (11,22):
        for arm in ARMS:
            model=Model(seed,arm).cuda().eval();ck=torch.load(ROOT/'models'/f'{arm}_{seed}.pt',weights_only=True)
            model.actor.load_state_dict(ck['actor']);model.timing.load_state_dict(ck['timing'])
            out[f'{arm}_{seed}']={s:evaluate(model,b,text) for s,b in banks.items()}
    atomic(ROOT/'diagnostics/cross_metric.json',out)
if __name__=='__main__':main()
