"""Project actual matched frozen-camera histories for an offline pose-free reader."""
import json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from audit_time import R,turn,write
from joint import JointActor
from paths import PhysicalActor
from protocol_time import sha

def atlas(frames,dest):
    thumbs=[Image.fromarray(a).resize((112,112),Image.Resampling.LANCZOS) for a in frames]
    cols=8;img=Image.new('RGB',(cols*112,((len(thumbs)+cols-1)//cols)*112))
    for i,f in enumerate(thumbs):img.paste(f,(112*(i%cols),112*(i//cols)))
    img.save(dest,quality=79,method=4)

def source_basis(net):
    rows=json.loads((R/'data/multichunk/cache/manifest.json').read_text())['splits']['train']
    sampled=[]
    # 6 evenly spaced observed frames per source demonstration, after common source normalization.
    for r in rows:
        with np.load(R/'data/encoder_v1c/features_all'/r['file']) as f:
            z=f['trained'];sampled.append(z[np.linspace(0,len(z)-1,6,dtype=int)])
    x=torch.as_tensor(np.concatenate(sampled),device='cuda').float()
    x=(x-net.vm)/net.vs;mean=x.mean(0);x-=mean;torch.manual_seed(135);_,s,v=torch.pca_lowrank(x,q=9,center=False,niter=4)
    return mean,v[:,:3],dict(source_episodes=len(rows),source_frames=len(x),first_three_variance_fraction=float(s[:3].square().sum()/x.square().sum()))

def as_js(path,var,data):
    tmp=path.with_suffix('.part');tmp.write_text('window.'+var+'='+json.dumps(data,separators=(',',':'),allow_nan=False)+';\n');tmp.replace(path)

@torch.inference_mode()
def geometry():
    root=R/'reader';media=root/'geometry';media.mkdir(parents=True,exist_ok=True)
    ref=R/'legacy/models/turn_11.pt';new=R/'models/physical_turn_11.pt';d=torch.load(ref,map_location='cpu',weights_only=True);old=JointActor('turn').cuda().eval();old.load_state_dict(d['state'])
    val=torch.load(new,map_location='cpu',weights_only=True);net=PhysicalActor('physical_turn').cuda().eval();net.load_state_dict(val['state'])
    mean,pc,details=source_basis(net);np.savez_compressed(root/'source_axes.npz',mean=mean.cpu().numpy(),basis=pc.cpu().numpy())
    with np.load(R/'inputs/text_clip.npz') as f:langs=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    cases=[]
    for p in sorted((R/'legacy_tapes/native/fixed_11_fixed').glob('*.npz')):
        with np.load(p) as f:
            z=torch.as_tensor(f['z'],device='cuda').float();q=torch.as_tensor(f['q'],device='cuda');a=torch.as_tensor(f['a'],device='cuda')
            prev=torch.cat((torch.zeros_like(a[:1]),a[:-1]));g=torch.as_tensor(langs[int(f['task_index'])],device='cuda').float()[None]
            tags=np.unique(np.r_[np.arange(0,len(z),2),len(z)-1]);ft=f['frames'].tolist();seq=[];atlas(f['rgb'],media/(p.stem+'.webp'))
            for ticks in np.array_split(tags,max(1,(len(tags)+23)//24)):
                t=torch.as_tensor(ticks,device='cuda');idx=(t[:,None]+torch.arange(-9,1,device='cuda')).clamp_min(0)
                zz,qq,aa,ss=z[idx],q[idx],prev[idx],idx.float();l=g.expand(len(t),-1)
                old_paths=[];new_paths=[]
                for j in range(3):
                    k=slice(j,j+8);args=(zz[:,k],qq[:,k],aa[:,k],ss[:,k],l);om,oe=old.observe(*args);nm,ne,_=net.context_at(*args[:3],ss[:,k]*.05,l)
                    old_paths.append(oe[:,-1]);new_paths.append(ne[:,-1])
                m,ne,pm,nb,v=net.encode(zz,qq,aa,ss*.05,l)
                _,_,_,neb,_=net.encode(zz,qq,aa,ss*.05,l,clock_view='emitted')
                old_em=torch.stack(old_paths,1);new_em=torch.stack(new_paths,1);raw=(zz[:,-8:]-net.vm)/net.vs
                bends=torch.stack((turn(raw),turn(oe),turn(old_em),nb,neb),1).cpu().numpy()
                vals=[(e-mean)@pc for e in (raw,oe,old_em,ne,new_em)]
                vals=[v.cpu().numpy() for v in vals]
                for i,k in enumerate(ticks):
                    seq.append([int(k),np.round(bends[i],4).tolist(),*[np.round(v[i],3).tolist() for v in vals]])
            cases.append(dict(id=p.stem,task=str(f['task_name']),suite=str(f['suite']),init=int(f['init']),ticks=len(z),goal=bool(f['success']),frames=ft,seq=seq))
    as_js(root/'geometry.js','trajectoryGeometry',dict(axes=details,old=sha(ref),physical=sha(new),cases=cases));(R/'geometry_reader.complete').touch()

def films():
    media=R/'reader/replays';media.mkdir(parents=True,exist_ok=True)
    arms={'fixed':'physical_fixed_11_fixed','direct':'physical_direct_11_dynamic','geometry':'physical_turn_11_dynamic','draw':'physical_turn_11_duration_draw',
          'emitted':'emitted_turn_11_dynamic','emittedDraw':'emitted_turn_11_duration_draw','legacy':'legacy_turn_11_turn','oldNoSlot':'clock_only/turn_11_turn'}
    examples={}
    for short,name in arms.items():
        folder=R/'native'/name if '/' not in name else R/'clock_only/native/turn_11_turn'
        paths=sorted(folder.glob('*.npz'));assert len(paths)==80,(short,len(paths))
        for p in paths:
            with np.load(p) as f:
                fname=short+'_'+p.stem+'.webp';atlas(f['rgb'],media/fname)
                row=dict(file=fname,goal=bool(f['success']),steps=int(f['steps']),frames=f['frames'].tolist(),cut=f['launch'].tolist())
                examples.setdefault(p.stem,{})[short]=row
    as_js(R/'reader/replays.js','nativeReplays',examples)
    (R/'films.complete').touch()
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=='geometry':
        while not (R/'locks/physical_turn_11.json').exists():time.sleep(12)
        geometry()
    else:films()
