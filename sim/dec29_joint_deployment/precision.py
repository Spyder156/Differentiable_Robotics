"""Reproduce tail-batch and recurrent precision differences on saved pixels before deployment."""
from collections import deque
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from deployment import Camera,windows,offline
from native import Online
from protocol import save
from study import HISTORY,TOTAL

@torch.inference_mode()
def run(src,out):
    cam=Camera(src,out/'tasks.json');t,i=windows(src)[0]
    with np.load(src/'shards'/f'task_{t}.npz') as f:
        im=f['rgb'][i];q=torch.tensor(f['q'][i],device='cuda').float();prev=torch.tensor(f['prev'][i],device='cuda').float();ix=f['index'][i].tolist()
    cached=torch.tensor(np.array(np.load(src/'cache'/f'task_{t}.npy',mmap_mode='r')[i]),device='cuda')
    net=cam.attach(src,'joint_geometry_11');live=[]
    for j in range(0,len(im),8):
        cam(im[j:j+8]);live.append(cam.hidden[:len(im[j:j+8])])
    live=torch.cat(live);zref=cam.from_hidden(cached,112);result={}
    for family,h in [('cache',cached),('live',live)]:
        for width in [8,28,112]:
            z=cam.from_hidden(h,width);cut,_=offline(net,z,q,prev,cam.text[t],'geometry')
            result[f'{family}_{width}']=dict(cut=cut,min_cosine_versus_cache112=float(F.cosine_similarity(zref,z).min()),max_delta=float((zref-z).abs().max()),fraction_unequal=float((zref!=z).float().mean()))
    motor={};net=cam.attach(src,'frozen_fixed_11')
    with np.load(src/'cache'/f'task_{t}.npz') as f:z=torch.tensor(f['z'][i],device='cuda').float()
    for fast in [True,False]:
        torch.backends.cudnn.allow_tf32=fast
        cut,batched=offline(net,z,q,prev,cam.text[t],'fixed');controller=Online(net,cam.text[t],'fixed')
        controller.prior=deque([((z[k:k+1]-net.zm)/net.zs,q[k:k+1],prev[k:k+1]) for k in range(HISTORY)],maxlen=HISTORY)
        act=[];pred=[]
        for j in range(HISTORY,HISTORY+TOTAL):
            controller.cmd=prev[j:j+1];native,raw=controller.step(z[j],q[j].cpu().numpy(),j-HISTORY);act.append(native);pred.append(raw)
        gold=(batched*net.ast+net.am).clamp(-1,1);gold[:,6]=torch.where(gold[:,6]>=0,1.,-1.)
        motor[str(fast)]=dict(cuts=controller.cuts,max_normalized_error=float((torch.stack(pred)-batched).abs().max()),max_native_error=float((torch.tensor(np.stack(act),device='cuda')-gold).abs().max()))
    save(out/'precision_receipt.json',dict(source_index=ix,hidden_match_fraction=float((live==cached).float().mean()),tail_batch=result,cudnn_motor_tf32=motor))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
