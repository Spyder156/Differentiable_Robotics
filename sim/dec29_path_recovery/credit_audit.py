"""Isolate the exact gradient of measured path return from regression/forecast losses."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from model import Gate,norm
from protocol import sha,write

def main(root):
    torch.set_num_threads(2)
    with np.load(root/'train.npz') as f:
        ids=f['ids'].tolist();x=torch.from_numpy(f['x'].astype('float32'));pay=torch.from_numpy(f['r'].astype('float32'))
    lock=json.loads((root/'fit_lock.json').read_text());rec={}
    for name,dig in lock['models'].items():
        ck=torch.load(root/'models'/(name+'.pt'),map_location='cpu',weights_only=True);net=Gate(ck['kind']);net.load_state_dict(ck['state']);net.eval()
        selected=lock['full_and_quarter_source_ids'][name.split('_')[0]];ix=[ids.index(k) for k in selected[::max(1,len(selected)//45)]]
        zz=norm(x[ix],ck['mu'],ck['sd']);ret=pay[ix];tracked={}
        if net.kind!='signed2':
            def values(_,args):tracked['parts']=args[0]
            def planes(_,args):tracked['pairs']=args[0]
            net.read[0].register_forward_pre_hook(values);net.pairs.register_forward_pre_hook(planes)
        s=net(zz);h=torch.sigmoid(3*(s-.15));survive=torch.cumprod(1-h,1);p=h*torch.cat([torch.ones_like(survive[:,:1]),survive[:,:-1]],1)
        objective=(survive[:,-1]*ret[:,0]+(p*(ret[:,1:]-.15)).sum(1)).mean()
        track=[s,net.mix.weight_hh_l0,net.obs[0].weight,*([tracked['parts'],tracked['pairs']] if tracked else [])]
        g=torch.autograd.grad(objective,track)
        row=dict(examples=len(ix),expected_path_utility=float(objective.detach()),stage_score_abs_grad=g[0].abs().mean(0).tolist(),mixer_recurrence_grad=float(g[1].norm()),frame_fusion_grad=float(g[2].norm()),training=False)
        if net.kind!='signed2':
            parts=g[3].square().mean((0,1)).sqrt();pairs=g[4].square().mean((0,1)).sqrt()
            row['readout_block_l2']=[float(v.norm()) for v in torch.split(parts,[64,64,64,64,16,6])]
            row['nonzero_pair_gradient_coordinates']=int((pairs>0).sum())
        assert min(row['stage_score_abs_grad'])>0 and row['mixer_recurrence_grad']>0
        rec[name]=row
    write(root/'credit_audit.json',dict(fit=sha(root/'fit_lock.json'),code=sha(Path(__file__)),objective='Expected native placement minus .15 per executed retry under first-stop probabilities. Excludes advantage regression and forecast auxiliary. Post-training gradient diagnostic on source only, zero parameter updates.',models=rec))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)

