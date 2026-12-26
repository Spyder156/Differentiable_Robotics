"""Export a real episode, source-fit 3-D axes, appearance attention and future commands."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from fit import ROOT,Policy,Bank,tensor


@torch.no_grad()
def run():
    assert (ROOT/'fit_lock.json').exists()
    spec=json.loads((ROOT/'design.json').read_text());source=Bank(spec['splits']['train'][::40]);demo=Bank(spec['splits']['unseen'][:1])
    with np.load('/workspace/aktok/text_clip.npz') as f:lang=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    folder=ROOT/'example';folder.mkdir(exist_ok=True)
    data={}
    for src,mode in [('raw','pooled'),('raw','spatial'),('raw','transfer'),('ema','transfer'),('inertia','transfer')]:
        ck=torch.load(ROOT/'models'/f'{src}_{mode}_128_11.pt',map_location='cuda',weights_only=True);net=Policy(mode,128).cuda().eval();net.load_state_dict(ck['weights']);n=ck['norm'];records=[]
        def states(bank):
            result=[]
            for st,length,t,e in bank.bounds:
                end=length//10*10;ix=torch.arange(st,st+end,device='cuda')[None];x,q,prev=bank.input(ix,src,n)
                reps=[];hook=net.spatial.register_forward_hook(lambda _,args,out:reps.append(out));out,_,_=net(x,q,prev,lang[t:t+1]);hook.remove()
                result.append((reps[0][0],out[0],ix[0]))
            return result
        fit=torch.cat([r[0][::5] for r in states(source)],0);mean=fit.mean(0);_,v=torch.linalg.eigh(torch.cov(fit.T));basis=v[:,-3:].flip(1)
        rep,y,ix=states(demo)[0];coords=((rep-mean)@basis).cpu().numpy();pred=(y*n['as']+n['am']).cpu().numpy()
        data[src+'_'+mode]=dict(coords=coords.tolist(),actions=pred.tolist(),source_episodes=len(source.bounds))
    st,length,t,e=demo.bounds[0];end=length//10*10
    frame_index=json.loads(Path('/workspace/aktok/frames224/index.json').read_text())
    left=next(r['start'] for r in frame_index if r['ep']==e);rgb=np.load('/workspace/aktok/frames224/all_img.npy',mmap_mode='r')
    for tick in range(0,end,3):Image.fromarray(rgb[left+tick]).save(folder/f'frame_{tick:03d}.jpg',quality=82)
    text=json.loads(Path('/workspace/aktok/tasks.json').read_text())[str(t)]
    (folder/'example.json').write_text(json.dumps(dict(episode=e,task=t,instruction=text,ticks=end,frames=list(range(0,end,3)),truth=demo.arr['a'][:end].cpu().tolist(),models=data)))

if __name__=='__main__':run()

