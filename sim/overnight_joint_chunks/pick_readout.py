"""Audit the actual frozen timing logits and decoder memory against full signed turns."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from joint import JointActor
from protocol import sha
from pick_transfer import prepare,descriptors,gallery,analyze

@torch.inference_mode()
def main(root):
    out=root/'pick_transfer';original=json.loads((out/'scores.json').read_text())
    spec=dict(comparison='Secondary analysis after signed-turn transfer. Measure actual native timing logits, the decoder memory readout and its signed changes, using the identical frozen models, observed inputs and source-only acquisition gallery. For scalar timing, distance to each physical class mean makes no assumption about whether replanning helps acquisition. No refit or future observation.')
    (out/'readout_protocol.json').write_text(json.dumps(spec,indent=2))
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    rows,arrays,lang=prepare(root,root/'data/acquisition_transfer');assert rows==json.loads((out/'rows.json').read_text())
    z,q,u,t=[torch.as_tensor(v,device='cuda') for v in arrays];results={};bags={}
    for mode in ('direct','turn','inertial_turn'):
        for seed in (11,22,33):
            key=f'{mode}_{seed}';p=root/'models'/(key+'.pt');assert sha(p)==original['weights'][key]
            model=JointActor(mode).cuda().eval();model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            logits=[];memory=[]
            for offset in range(0,len(rows),24):
                i=slice(offset,offset+24)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    h,path=model.observe(z[i].float(),q[i],u[i],t[i],lang[i])
                    logit,_=model.hazard(h,path)
                logits.append(logit.float().cpu().numpy());memory.append(h[:,-3:].float().cpu().numpy())
            data={'memory_'+k:v for k,v in descriptors(np.concatenate(memory)).items()};data['native_timing_logit']=np.concatenate(logits)
            margins=gallery(data,data,rows);results[key]={k:analyze(v,rows) for k,v in margins.items()};bags.setdefault(mode,[]).append(margins)
        results[mode+'_ensemble']={k:analyze(np.mean([x[k] for x in bags[mode]],0),rows) for k in bags[mode][0]}
    (out/'readout_scores.json').write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':main(Path(sys.argv[1]))
