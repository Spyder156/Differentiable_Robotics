"""Ask two questions of the same observation, then difference them across identical-command native trials."""
import collections, itertools
import numpy as np
import torch
from bank import Bank,R
from observer import Observer
from report import diff
from train import savejson


@torch.inference_mode()
def one(net,b):
    items=[(i,j) for i in range(b.N) for j in range(b.nobj[i])]
    scores=np.full_like(b.outcomes,np.nan)
    for start in range(0,len(items),64):
        ii,jj=np.array(items[start:start+64]).T
        inputs,_=b.batch(ii,b.time(ii,"decision"),jj)
        with torch.autocast("cuda",torch.bfloat16):pred=net(*inputs)[0][:,0]
        scores[ii,jj]=pred.float().sigmoid().cpu().numpy()
    return scores


def main():
    dst=R/"binding";dst.mkdir(exist_ok=True)
    for split in ("newlayout","newtask"):
        b=Bank(split,"cuda");labels=b.outcomes
        examples=[]
        for group,ix in b.groups.items():
            for i,j in itertools.combinations(ix,2):
                assert b.objects[i]==b.objects[j]
                for a,c in itertools.combinations(range(b.nobj[i]),2):
                    p=labels[i,a]-labels[i,c];q=labels[j,a]-labels[j,c]
                    if p!=q:examples.append((i,j,a,c,p-q,bool(p*q<0)))
        if not examples:
            savejson(dst/(split+".json"),dict(n=0));continue
        exp=np.array(examples);i,j,a,c=exp[:,:4].astype(int).T;sign=exp[:,4];hard=exp[:,5].astype(bool)
        task=np.array([b.rows[v]["task_name"] for v in i]);groups=np.array([b.rows[v]["group"] for v in i]);scores={}
        for mode in ("causal_all","prefix_all","last_all","prefix_state","prefix_vision","prefix_nogoal"):
            seeds=[]
            for seed in (11,22,33):
                ck=torch.load(R/"models"/(mode+"_s"+str(seed)+".pt"),map_location="cpu",weights_only=True)
                model=Observer(mode).cuda().eval();model.load_state_dict(ck["state"]);seeds.append(one(model,b))
            s=np.mean(seeds,axis=0)
            interaction=((s[i,a]-s[i,c])-(s[j,a]-s[j,c]))*sign
            hit=np.where(abs(interaction)<1e-6,.5,(interaction>0).astype(float))
            scores[mode]=dict(all=diff(hit,np.full_like(hit,.5),task),genuine_identity_reversal=diff(hit[hard],np.full_like(hit[hard],.5),task[hard]))
            np.savez_compressed(dst/(split+"_"+mode+".npz"),score=s,ids=[r["id"] for r in b.rows],interactions=interaction,correct=hit)
        savejson(dst/(split+".json"),dict(interactions=len(exp),physical_groups=len(set(groups)),genuine_identity_reversal=int(hard.sum()),
                 reversal_groups=len(set(groups[hard])),methods=scores))
        np.savez_compressed(dst/(split+"_queries.npz"),examples=exp,task=task,group=groups)
    (R/"binding.complete").touch()

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");main()
