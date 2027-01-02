"""Independent post-update stochastic-law check on the first eight acquired source episodes."""
import numpy as np
import torch
from engine import load,read
from fit import R,dump,sha
from model import D

@torch.inference_mode()
def law(model,bank):
    means=[];scores=[]
    for x in bank:
        body=torch.from_numpy(x['body']).cuda()
        t=torch.arange(len(body),device='cuda')
        history=body[(t[:,None]+torch.arange(-4,1,device='cuda')).clamp_min(0)]
        openings=x['launch'];idx=np.flatnonzero(x['optional'])
        if model.geometric:
            ptr=model.states(history,route=True)
            means.append(model.mean(history[openings],ptr[openings]).cpu().numpy())
            scores.append(model.clock(ptr[idx],torch.as_tensor(x['due'][idx],device='cuda'),torch.as_tensor(x['age'][idx],device='cuda').float(),torch.as_tensor(x['left'][idx],device='cuda').float()).cpu().numpy())
        else:means.append(model.mean(history[openings]).cpu().numpy())
    return np.concatenate(means),np.concatenate(scores) if scores else None

def main():
    result={}
    for arm in ('native_return','geometry_return'):
        bc=R/'models'/f'{arm}_2500_bc.pt';m=load(bc)
        group=R/'return'/f'{arm}_2500/group_0';g=read(group.with_suffix('.json'));bank=[]
        for cid in g['cases']:
            p=R/'runs/source'/arm/'2500'/(cid+'.npz')
            with np.load(p) as f:bank.append({k:f[k] for k in ('body','launch','optional','due','age','left','mean')})
        before,score=law(m,bank);assert np.max(np.abs(np.concatenate([b['mean'] for b in bank])-before))<1e-6
        update=torch.load(group.with_suffix('.pt'),map_location='cpu',weights_only=False)
        m.load_state_dict(update['delta'],strict=False)
        after,newscore=law(m,bank);delta=np.abs(after-before)
        assert delta.max()>0
        out=dict(source_cases=g['cases'],chunks=len(delta),prior_mean_abs_change_p50_max=np.quantile(delta,[.5,1]).tolist(),conditional_action_drift=g['conditional_action_drift'],source_checkpoint=sha(bc),update_checkpoint=sha(group.with_suffix('.pt')))
        if score is not None:
            shift=np.abs(newscore-score);assert shift.max()>0
            out.update(elective_choices=len(shift),signed_hazard_logit_abs_change_p50_max=np.quantile(shift,[.5,1]).tolist())
        result[arm]=out
    dump(R/'profiles/acquired_law_audit.json',result)
if __name__=='__main__':main()
