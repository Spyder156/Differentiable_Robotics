"""Reconstruct one deterministic source-validation path under three metrics."""
import json,time
import numpy as np
import torch
from torch.nn import functional as F
from metric import ROOT,BASE,DATA,H,K,Model,scales,permute,atomic,words
from train import Bank
from straight_model import VisualEncoder

@torch.inference_mode()
def main():
    while not (ROOT/'fit.complete').exists():time.sleep(10)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    row=json.loads((DATA/'design.json').read_text())['splits']['validation'][0]
    vision=VisualEncoder(False).cuda().eval()
    vision.load_state_dict(torch.load(BASE/'encoders/predictive.pt',weights_only=True)['encoder'])
    bank=Bank([row],vision);offset=int(np.random.default_rng(11301).random()*(bank.length[0]-K+1))
    pack=bank.sample(np.array([0]),np.array([offset]),words(BASE/'data/text_clip.npz'))
    model=Model(11,'original').cuda().eval();ck=torch.load(ROOT/'models/original_11.pt',weights_only=True)
    model.actor.load_state_dict(ck['actor']);model.timing.load_state_dict(ck['timing'])
    cost,lp,path=model(pack);scale=scales(BASE/'data/projections.npz').cuda().flatten()
    charts={};paths={}
    for k,w in [('white',torch.ones_like(scale)),('original',scale),('permuted',permute(scale.reshape(17,32)).flatten())]:
        x=path[0]*w;vel=x.diff(dim=0);cos=F.cosine_similarity(vel[1:],vel[:-1],dim=-1,eps=1e-6)
        logit=model.timing.bias-model.timing.gain*F.pad(cos,(2,0));h=logit[H-1+6:H-1+14]
        logp=F.pad(F.logsigmoid(-h).cumsum(0),(1,0))+F.pad(F.logsigmoid(h),(0,1))
        if k=='original':torch.testing.assert_close(logp,lp[0])
        center=(x-x[H-1]).cpu().numpy();paths[k]=center
        charts[k]=dict(bend_deg=torch.rad2deg(torch.acos(cos.clamp(-1,1)))[H-3:H-3+K].tolist(),
                       prior=logp.exp().tolist(),posterior=(logp-cost[0]/.025).softmax(0).tolist())
    pool=np.concatenate(list(paths.values()));_,_,v=np.linalg.svd(pool,full_matrices=False)
    for k,x in paths.items():
        xyz=x@v[:3].T;charts[k]['xyz']=xyz[H-1:].tolist();charts[k]['projected_energy']=float((xyz**2).sum()/(x**2).sum())
    atomic(ROOT/'diagnostics/source_example.json',dict(validation_episode=row,window_start=offset,fit='original_11',phases=list(range(6,15)),
        normalized_cost=cost[0].tolist(),charts=charts,caption='Same actor weights, same recorded sequence, same nine replacement costs. Shared PCA axes fitted to these three recentered display paths; bend measured on all 544 coordinates.'))
if __name__=='__main__':main()
