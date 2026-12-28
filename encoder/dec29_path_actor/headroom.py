"""Measure available timing headroom under the exact held-out ordered imitation objective."""
import json
import numpy as np
import torch
from study import DATA,ROOT,PathActor,words,frozen,image,sha,dump
from fit import Bank
def summary(values):
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),p90=float(np.percentile(values,90)),p99=float(np.percentile(values,99)))
@torch.inference_mode()
def run():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');spec=json.loads((ROOT/'protocol.json').read_text())
    bank=Bank(json.loads((DATA/'design.json').read_text())['splits']['unseen'],image());ids,offsets=bank.calib();text=words();out={}
    for seed in spec['seeds']:
        a=frozen(seed)
        for mode in ('geometry','direct','fixed'):
            key=f'{mode}_{seed}';weights=ROOT/'models'/(key+'.pt');ck=torch.load(weights,weights_only=True);v=ck['state']
            net=PathActor(mode,v['basis'],v['mean']).cuda().eval();net.load_state_dict(v);costs=[];scores=[]
            for start in range(0,len(ids),24):
                ii=ids[start:start+24];c,s,_,_=net(bank.sample(ii,offsets[ii],text,a),a);costs.append(c.cpu().numpy());scores.append(s.cpu().numpy())
            cost=np.concatenate(costs);score=np.concatenate(scores);best=cost.min(1);fixed=cost[:,4]
            chose=np.argmax(np.c_[score>=ck['threshold'],np.ones(len(ids),bool)],1) if mode!='fixed' else np.full(len(ids),4)
            applied=cost[ids,chose];regret=fixed-best;win=np.argmin(cost,1)
            out[key]=dict(episodes=len(ids),weight=sha(weights),chosen_mean=float(applied.mean()),fixed_mean=float(fixed.mean()),
                hindsight_mean=float(best.mean()),uniform_phase_mean=float(cost.mean()),hindsight_phase_hist=np.bincount(win,minlength=9).tolist(),
                fixed_minus_hindsight=summary(regret),chosen_minus_hindsight=summary(applied-best),fixed_minus_chosen=summary(fixed-applied),
                optimum_cut_hit=int((win==chose).sum()),total_available_gain=float(regret.sum()),actual_chosen_gain=float((fixed-applied).sum()),
                windows_chosen_wins=int((applied<fixed-1e-6).sum()),windows_chosen_losses=int((applied>fixed+1e-6).sum()))
    dump(ROOT/'headroom.json',out)
if __name__=='__main__':run()
