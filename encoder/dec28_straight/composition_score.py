"""Execute a 49-plan visual search against measured outcomes for 42 unseen action combinations."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from pixel_camera import PixelCamera
from straight_model import World
from train import sha,atomic


@torch.inference_mode()
def score(net,norm,hist,prev,cmd,target,states):
    z=net.encoder(hist);goals=net.encoder(target);m,sd=norm
    def packet(a):
        x=((a-m)/sd).reshape(len(a),28);return torch.cat([x,x.new_ones((len(x),1))],1)
    packed=packet(prev.reshape(3,4,7));h=None
    for t in range(3):_,h=net.advance(z[t:t+1],packed[t:t+1],h)
    ids=torch.cartesian_prod(torch.arange(7,device=z.device),torch.arange(7,device=z.device))
    controls=packet(cmd[:,None].expand(-1,4,-1));h=h.reshape(1,17,-1).expand(49,-1,-1).reshape(49*17,-1).contiguous()
    x,h=net.advance(z[3:4].expand(49,-1,-1),controls[ids[:,0]],h);x,h=net.advance(x,controls[ids[:,1]],h)
    costs=(x[:,None]-goals[None]).square().mean((2,3));choice=costs.argmin(0)
    ee=1000*states[:,:3];jaw=1000*(states[:,6]-states[:,7]);ee_dist=torch.cdist(ee,ee,compute_mode='donot_use_mm_for_euclid_dist');jaw_dist=(jaw[:,None]-jaw[None]).abs()
    def stats(chosen,goal):
        e=ee_dist[chosen,goal];j=jaw_dist[chosen,goal]
        return [float((chosen==goal).float().mean()),float(e.mean()),float(j.mean()),float(((e<=3)&(j<=5)).float().mean())]
    g=torch.arange(49,device=z.device);off=ids[:,0]!=ids[:,1];rev=ids[:,1]*7+ids[:,0];distinct=(ee_dist[rev,g]>3)|(jaw_dist[rev,g]>5)
    def group(mask):
        goals=g[mask]
        if not len(goals):return dict(n=0,model=None,random=None)
        allgoals=goals[None,:].expand(49,-1).reshape(-1);allchoices=g[:,None].expand(-1,len(goals)).reshape(-1)
        return dict(n=len(goals),model=stats(choice[goals],goals),random=stats(allchoices,allgoals))
    return dict(distinct_commands=group(off),order_observable=group(off&distinct),repeated=group(~off),choices=choice.cpu().tolist(),order_effects=dict(ee=ee_dist[rev,g].cpu().tolist(),jaw=jaw_dist[rev,g].cpu().tolist()))


def run(root,base,trained):
    spec=json.loads((root/'protocol.json').read_text());freeze=json.loads((trained/'models_frozen.json').read_text());assert len(freeze)==12
    src=trained/'models';camera=PixelCamera(base/'dino',base/'data/projections.npz').cuda().eval()
    input_hashes={};records=[]
    for r in spec['items']:
        fpath=root/'scenes'/(r['key']+'.npz');input_hashes[r['key']]=sha(fpath)
        with np.load(fpath) as f:
            with torch.inference_mode():
                image=np.concatenate([f['history'],f['endpoints']]);tokens=torch.cat([camera.cells(camera.prefix(a)) for a in np.array_split(image,3)])
            records.append((r,tokens[:4],torch.tensor(f['history_actions'],device='cuda'),torch.tensor(f['actions'],device='cuda'),tokens[4:],torch.tensor(f['state'],device='cuda')))
    atomic(root/'score_lock.json',dict(protocol=sha(root/'protocol.json'),models=freeze,inputs=input_hashes,score_code=sha(Path(__file__))))
    results={}
    for key,digest in sorted(freeze.items()):
        fpath=src/(key+'.pt');assert sha(fpath)==digest;ck=torch.load(fpath,weights_only=True,map_location='cuda')
        net=World().cuda().eval();net.load_state_dict(ck['world']);rows=[]
        for r,*tensors in records:rows.append(dict(key=r['key'],task=r['task'],**score(net,ck['action_norm'],*tensors)))
        results[key]=rows;print(key,np.mean([v['distinct_commands']['model'] for v in rows],0).round(4),flush=True)
    atomic(root/'results.json',dict(lock=sha(root/'score_lock.json'),results=results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('trained',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root,a.base,a.trained)

