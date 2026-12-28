"""Apply matched input, coordinate and sequence-order interventions after selecting fits."""
import json,time
import numpy as np
import torch
from torch.nn import functional as F
from fit import Bank
from study import ROOT,DATA,H,K,PathActor,frozen,image,words,sha,dump

@torch.inference_mode()
def main():
    while not (ROOT/'fit.complete').exists():time.sleep(8)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    spec=json.loads((ROOT/'protocol.json').read_text());rows=json.loads((DATA/'design.json').read_text())['splits']['unseen']
    text=words();bank=Bank(rows,image());ids,off=bank.calib()
    donor=ids.copy()
    for k in np.unique(bank.task):
        selected=ids[bank.task==k];assert len(selected)>1;donor[selected]=np.roll(selected,-1)
    proportional=(off/(bank.length-K+1)*(bank.length[donor]-K+1)).astype(int)
    output={}
    for seed in spec['seeds']:
        actor=frozen(seed)
        for method in ('geometry','direct','fixed'):
            key=f'{method}_{seed}';ck=torch.load(ROOT/'models'/(key+'.pt'),weights_only=True);state=ck['state']
            net=PathActor(method,state['basis'],state['mean']).cuda().eval();net.load_state_dict(state)
            stats={};norms=[];signals=[];mcodes=[]
            def record(label,x):
                stats.setdefault(label,[]).extend(x.detach().cpu().flatten().tolist())
            for start in range(0,len(ids),20):
                ix=ids[start:start+20];pack=bank.sample(ix,off[ix],text,actor);vis,q,p,goal,y=pack
                dv=bank.sample(donor[ix],proportional[ix],text,actor)[0]
                code=net.mixed(net.observe(vis,None,q,p,goal,actor));don=net.mixed(net.observe(dv,None,q,p,goal,actor))
                first=H+1;c=code[:,first:first+K];d=don[:,first:first+K]
                def scores(m):
                    return net.score(m)[0][:,first+6:first+14]
                def firstcut(score):return torch.cat([score>=ck['threshold'],torch.ones(len(score),1,dtype=torch.bool,device='cuda')],1).float().argmax(1)+6
                l=scores(code);l2=scores(don);f=firstcut(l);g=firstcut(l2)
                record('donor_cut_changed',(f!=g).float());record('donor_logit_abs',(l-l2).abs().mean(1))
                tok=net.issue(code[:,2:2+H],actor);swap=net.issue(don[:,2:2+H],actor);seq=net.decode(tok)
                record('donor_token_rms',(tok-swap).square().mean(1).sqrt())
                record('ordered_plan_l1',(seq-y).abs().mean((1,2)));record('reversed_plan_l1',(seq.flip(1)-y).abs().mean((1,2)))
                record('unordered_mean_l1',(seq.mean(1,keepdim=True)-y).abs().mean((1,2)));record('zero_token_l1',(net.decode(torch.zeros_like(tok))-y).abs().mean((1,2)))
                record('donor_plan_l1',(net.decode(swap)-y).abs().mean((1,2)))
                vel=c.diff(dim=1);norms.extend(vel.square().mean(1).cpu().numpy())
                mcodes.extend(c.mean(1).cpu().numpy());signals.append(l.cpu().numpy())
                for quarter in range(4):
                    mask=code.clone();mask[:,:,quarter*48:(quarter+1)*48]=0
                    altered=scores(mask);record(f'omit_quarter_{quarter}_score_abs',(altered-l).abs().mean(1))
                    record(f'omit_quarter_{quarter}_cut_changed',(firstcut(altered)!=f).float())
                # With the native ACT seed history intact, decoding its full PCA token is a lossless initialization control.
                with torch.autocast('cuda',dtype=torch.bfloat16):raw,_,_=actor.plan(code[:,2:2+H])
                flat=raw.float().flatten(1);project=(flat-net.mean)@net.basis
                record('initial_full_chart_max_abs',(project@net.basis.T+net.mean-flat).abs().amax(1))
            energy=np.mean(norms,0);ev=np.linalg.svd(np.asarray(mcodes)-np.mean(mcodes,0),compute_uv=False)**2;rate=ev/ev.sum()
            output[key]=dict(heldout_episodes=len(ids),means={k:float(np.mean(v)) for k,v in stats.items()},
               counts={'donor_cut_changed':int(sum(stats['donor_cut_changed']))},token_max_roundtrip=float(max(stats['initial_full_chart_max_abs'])),
               active_mixed_coordinates=int((energy>1e-8).sum()),effective_mixed_rank=float(np.exp(-(rate*np.log(rate+1e-14)).sum())),
               displacement_energy_by_quarter=[float(p.sum()/energy.sum()) for p in np.split(energy,4)],weight=sha(ROOT/'models'/(key+'.pt')))
    dump(ROOT/'probes.json',output)
if __name__=='__main__':main()
