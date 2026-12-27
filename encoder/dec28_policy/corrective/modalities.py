"""Same-weight sensory knockouts on source-validation histories. No native or teacher outcomes tune a policy."""
import copy
import json
from pathlib import Path
import torch
from control import ROOT,Feedback,parent,native,sha,save_json
from train import requery,prepare,measure

@torch.no_grad()
def analyze(seed):
    base=parent(ROOT,seed);data=requery(ROOT,base,seed);model=Feedback().cuda().eval()
    ck=ROOT/'models'/f'innovation_{seed}.pt';model.load_state_dict(torch.load(ck,weights_only=True))
    compare=copy.deepcopy(model);x=prepare(base,compare,data)
    if not torch.equal(model.basis,compare.basis):raise ValueError('Training PCA coordinates changed during source replay')
    i=torch.where(x['val'])[0];ctx=x['ctx'][i];est=model.forecast(ctx);eq=x['eq'][i];q=x['q'][i];v=x['v'][i]
    scale=base.actor.astd.clamp_min(.03)
    def output(view,state):return x['stale'][i]+model(ctx,est,eq,view,state,'innovation')*scale
    intact=native(output(v,q));rows={}
    for name,view,state in [('intact',v,q),('zero_visual_innovation',est,q),('zero_proprio_innovation',v,eq),('zero_both',est,eq)]:
        raw=output(view,state);cmd=native(raw);d=(cmd-intact).abs()
        rows[name]=dict(mean_absolute_arm_change=float(d[:,:6].mean()),gripper_sign_changes=int((d[:,6]>0).sum()),
            validation_error=measure(raw,x['target'][i],scale).tolist())
    return dict(seed=seed,source_validation_windows=len(i),weight=sha(ck),results=rows)
if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    for s in (11,22):
        result=analyze(s);save_json(ROOT/'models'/f'modalities_{s}.json',result);print(result,flush=True)
