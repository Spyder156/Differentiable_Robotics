"""Measure matched one-step and full-horizon action errors using the same demonstration starts."""
import json
from pathlib import Path
import numpy as np
import torch
from train import ROOT,CACHE,SEEDS,KINDS,data,sample,digest
from model import ChunkMotor,K


@torch.inference_mode()
def run():
    splits=json.loads((CACHE/'manifest.json').read_text())['splits'];results={}
    for split in ('validation','unseen'):
        bank=data(splits[split]);starts=torch.arange(0,len(bank['a']),13,device='cuda')
        for seed in SEEDS:
            for kind in KINDS:
                path=ROOT/'models'/f'{kind}_{seed}.pt';lock=json.loads(path.with_suffix('.json').read_text())
                if digest(path)!=lock['model']:raise ValueError(path)
                net=ChunkMotor(kind).cuda().eval();net.load_state_dict(torch.load(path,weights_only=True))
                for condition in (['live','zero','held_feedback'] if kind=='destination' else ['live','zero'] if kind=='hybrid' else ['live']):
                    totals=np.zeros((K,3))
                    for t in starts.split(96):
                        hist,now,raw,valid=sample(bank,t);h=torch.full_like(t,10)
                        seq,move,_=net.predict(*hist,h,zero=condition=='zero')
                        if kind=='destination':
                            actual=tuple(v[:,:1].expand(-1,K,-1) for v in now) if condition=='held_feedback' else now
                            seq=net.feedback_action(move,hist[0][:,-1],*actual,torch.arange(K,device='cuda').expand(len(t),-1))
                        pred=net.native(seq)
                        xyz=(pred[:,:,:3]-raw[:,:,:3]).abs().mean(-1);grip=((pred[:,:,6]>0)!=(raw[:,:,6]>0)).float()
                        totals+=torch.stack([(xyz*valid).sum(0),(grip*valid).sum(0),valid.sum(0)],-1).cpu().numpy()
                    values=totals[:,:2]/totals[:,2:];results[f'{split}/{kind}/{seed}/{condition}']=dict(age=list(range(K)),translation_mae=values[:,0].tolist(),gripper_error=values[:,1].tolist(),n=totals[:,2].astype(int).tolist())
        del bank
    (ROOT/'offline_ages.json').write_text(json.dumps(results));print('complete',len(results),flush=True)


if __name__=='__main__':run()
