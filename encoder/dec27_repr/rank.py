"""Compare effective visual dimension on each complete held-out demonstration."""
import json
from pathlib import Path
import numpy as np
import torch
from fit import ROOT,Policy,Bank,tensor


@torch.no_grad()
def main():
    spec=json.loads((ROOT/'design.json').read_text())['splits'];bank=Bank(spec['unseen'])
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    stats={}
    for p in sorted(list((ROOT/'models').glob('*_128_*.pt'))+list((ROOT/'correction').glob('*/*.pt'))):
        ck=torch.load(p,map_location='cuda',weights_only=True);m=Policy(ck['mode'],128).cuda().eval();m.load_state_dict(ck['weights']);rows=[]
        for off in range(0,len(bank.bounds),16):
            group=bank.bounds[off:off+16];lens=np.array([z[1]//10*10 for z in group]);T=lens.max()
            idx=tensor(np.array([v[0] for v in group])[:,None]+np.minimum(np.arange(T)[None],lens[:,None]-1))
            x=bank.arr[ck['source']][idx].float();lang=m.task(text[[z[2] for z in group]])[:,None].expand(-1,T,-1)
            reg=m.regions(m.patch(x)+m.pos).reshape(len(group),T//10,10,4,48).mean(2)
            b=torch.nn.functional.pad(reg[:,:-1],(0,0,0,0,1,0)).repeat_interleave(10,1)
            s=m.spatial_state(x,lang,torch.cat([x[:,:1],x[:,:-1]],1),b)
            mask=torch.arange(T,device='cuda')[None,:,None]<tensor(lens)[:,None,None]
            centered=(s-(s*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True))*mask
            eig=torch.linalg.eigvalsh(centered.transpose(1,2)@centered).clamp_min(0).flip(1)
            top=(eig[:,:3].sum(1)/eig.sum(1)).cpu().numpy();pr=(eig.sum(1).square()/eig.square().sum(1)).cpu().numpy()
            rows.extend([[z[3],z[2],float(a),float(b)] for z,a,b in zip(group,top,pr)])
        key=(p.parent.name,p.stem.rsplit('_',1)[0]);stats.setdefault('/'.join(key),[]).append(np.array(rows)[:,2:])
    out={k:dict(median_episode_top3=float(np.median(np.stack(v).mean(0)[:,0])),median_episode_effective_rank=float(np.median(np.stack(v).mean(0)[:,1]))) for k,v in stats.items()}
    (ROOT/'rank.json').write_text(json.dumps(dict(n=379,dimensions=128,seeds=[11,22,33],description='Each visual state is centered within each episode. Median across episodes of seed-mean top-three variance/participation ratio. Every nonpadding tick is included.',results=out),indent=2))
if __name__=='__main__':torch.set_num_threads(2);main()

