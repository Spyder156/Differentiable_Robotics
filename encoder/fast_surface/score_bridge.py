"""Evaluate sparse visual innovations using original causal language attention and pi0.5 clocks."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from bridge import STRIDE,Innovation,InnovationStream
from cached_teacher import CachedTeacher
from train_bridge import DEST,MODES,dataset,sequence
from student import ROOT,SEEDS,digest
from train_student import now,save
from score_student import assemble,choices,heads,official_windows,summarize,state_metrics,load_model
from native_anchor import AnchorAssets
from sparse import SparseStream
from benchmark import source_clips


def restored(name,freeze):
    p=DEST/'models'/f'{name}.pt'
    if digest(p)!=freeze['weights'][p.name]:raise ValueError(name)
    ck=torch.load(p,map_location='cuda',weights_only=True)
    net=Innovation(ck['mode']).cuda().eval();net.load_state_dict(ck['model']);return net


@torch.inference_mode()
def full_state(assets,u,task):
    # The teacher's affine DINO projection commutes with its scalar exponential filter.
    # Conditioning, positional encoding and the original causal attention layers follow unchanged.
    s=assets.surface;carry=u[0];history=[]
    for v in u:
        carry=assets.alpha*v+(1-assets.alpha)*carry;history.append(carry)
    x=s.inp[1](torch.stack(history));tick=torch.arange(len(x),device=x.device,dtype=x.dtype)
    ph=2*torch.pi*tick[:,None]/x.new_tensor([32,64,128,256,512])[None]
    x=x+s.pos(torch.cat((ph.sin(),ph.cos()),1));wm=assets.wordmask[task].bool();language=s.txt(assets.words[task][wm])+s.txt_type
    L=len(language);n=len(x);joint=torch.cat((language,x),0)[None]
    mask=torch.zeros((L+n,L+n),dtype=torch.bool,device=x.device);mask[:L,L:]=True;mask[L:,L:]=torch.ones((n,n),dtype=torch.bool,device=x.device).triu(1)
    return s.out(s.mix(joint,mask=mask))[0,L:]


@torch.inference_mode()
def benchmark():
    freeze=json.loads((DEST/'freeze.json').read_text());assets=AnchorAssets()
    parent=CachedTeacher(assets);nets={k:restored(k,freeze) for k in ['pixels_s11','no_current_pixels_s11']}
    rows,frames=source_clips();names=['dense','cached_dense','hold','velocity',*nets]
    obs={k:[] for k in names};ordering=np.random.default_rng(87973);samples={}
    for b,(row,ims) in enumerate(zip(rows[:5],frames[:5])):
        for mid in ordering.permutation(len(names)):
            name=names[mid];times=[];zs=[];task=row['task']
            for t,image in enumerate(ims):
                torch.cuda.synchronize();start=perf_counter()
                if t==0:
                    parent.words.pop(task,None)
                    if name=='dense':engine=SparseStream(assets,task,1)
                    elif name=='cached_dense':engine=parent.state(task)
                    else:engine=InnovationStream(parent,task,name,nets.get(name))
                z=engine.observe(assets.vision_batch([image])[0]) if name=='cached_dense' else engine.observe(image)
                torch.cuda.synchronize();times.append(1000*(perf_counter()-start));zs.append(z)
            obs[name].append(times);samples[(b,name)]=torch.stack(zs)
        print('timed bridge scene',b+1,flush=True)
    out={}
    for n in names:
        x=np.array(obs[n]);out[n]=dict(ms_per_control=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),first_ms=float(x[:,0].mean()),
                                     measured_tick_ms=float(x[:,::STRIDE].mean()),between_tick_ms=float(x[:,np.arange(x.shape[1])%STRIDE!=0].mean()),episode_means=x.mean(1).tolist())
    gaps=[float(abs(samples[(i,'dense')]-samples[(i,'cached_dense')]).max()) for i in range(5)]
    save(DEST/'time_observations.json',obs)
    save(DEST/'timing.json',dict(utc=now(),gpu=torch.cuda.get_device_name(0),methods=out,max_dense_vs_cached_state=max(gaps),source_episode_ids=[r['id'] for r in rows[:5]],
                                  controls_per_episode=160,protocol='Host native 256px storage, real resize/camera/teacher and small student, one GPU synchronization per tick, randomized paired arm order. Text cache initialized at each episode; excludes public motor/simulator. Original GPU shared.'))


@torch.inference_mode()
def evaluate(phase):
    if phase=='unseen' and not (DEST/'native_candidate.json').exists():raise ValueError('Lock candidate on source first')
    root=DEST/phase;root.mkdir(exist_ok=True)
    freeze=json.loads((DEST/'freeze.json').read_text());assets=AnchorAssets(load_vision=False);bank=heads()
    rows=dataset(assets,phase);ref=[e['z'] for e in rows]
    state_scale=load_model('semantic_motion_s11',json.loads((ROOT/'freeze.json').read_text())).std
    z,q,a,ids=assemble(rows,None,ref);rt=choices(bank,z,q,a);program,costs=official_windows(phase)
    targ,q2,a2,official_ids=assemble(rows,program,ref);og=choices(bank,targ,q2,a2)
    c=np.stack([costs[int(e),int(t)] for _,e,t in official_ids]);ix=np.arange(len(c))
    names=['every_measurement','hold','velocity']+[f'{m}_s{s}' for m in MODES for s in SEEDS]
    for name in names:
        dest=root/f'{name}.json'
        if dest.exists():continue
        net=restored(name,freeze) if name not in ('every_measurement','hold','velocity') else None
        zs=[];sensor=[];details=[]
        for e in rows:
            u=e['u'] if name=='every_measurement' else sequence(net,e,name);y=full_state(assets,u,e['task']);zs.append(y)
            mask=torch.arange(len(y),device=y.device)%STRIDE>0
            err=(u[mask]-e['u'][mask]).abs().mean()
            referr=(e['u'][mask]-e['u'][(torch.arange(len(y),device=y.device)[mask]//STRIDE)*STRIDE]).abs().mean()
            sensor.append(float(err/referr.clamp_min(1e-8)));details.append(state_metrics(e,y,state_scale))
        zz,_,_,keys=assemble(rows,None,zs);of,_,_,keys2=assemble(rows,program,zs)
        if not np.array_equal(keys,ids) or not np.array_equal(keys2,official_ids):raise RuntimeError('Window order changed')
        pred=choices(bank,zz,q,a);op=choices(bank,of,q2,a2);allstats={};official={};split={}
        for m in bank:
            actual,log=pred[m];gold,gl=rt[m];allstats[m]=summarize(actual,gold,ids[:,0],log,gl)
            sc,sl=op[m];tc,tl=og[m];official[m]=summarize(sc,tc,official_ids[:,0],sl,tl)
            diff=c[ix,sc]-c[ix,tc];groups=np.array([diff[official_ids[:,0]==k].mean() for k in np.unique(official_ids[:,0])])
            bs=np.random.default_rng(83673).choice(groups,(6000,len(groups))).mean(1)
            official[m].update(motor_cost=float(c[ix,sc].mean()),reference_cost=float(c[ix,tc].mean()),fixed8=float(c[:,2].mean()),macro_cost_delta=float(groups.mean()),group95_cost=np.percentile(bs,[2.5,97.5]).tolist(),costs=c[ix,sc].tolist())
            split[m]=actual+6;split['official_'+m]=sc+6
        metrics={k:float(np.average([d[k] for d in details],weights=[d['frames'] for d in details])) for k in ['standardized_mae','raw_mae','cosine','derivative_error_relative','centered_motion_error']}
        np.savez_compressed(root/f'{name}.npz',**split,ids=ids,official_ids=official_ids)
        save(dest,dict(sensor_error_to_hold=float(np.median(sensor)),state=metrics,all_blocks=allstats,official=official,episodes=details))
        print('innovation',phase,name,round(metrics['standardized_mae'],3),[round(allstats[m]['exact'],3) for m in bank],flush=True)
    save(root/'complete.json',dict(utc=now(),files={k:digest(root/f'{k}.json') for k in names},n=len(rows),blocks=len(ids),official=len(official_ids)))


def candidate():
    timing=json.loads((DEST/'timing.json').read_text())['methods'];allvals={};passed=[]
    for n in ['hold','velocity','pixels_s11','no_current_pixels_s11']:
        rep=json.loads((DEST/'validation'/f'{n}.json').read_text());speed=timing['dense']['ms_per_control']/timing[n]['ms_per_control']
        q={m:[r['exact'],r['motor_cost']-r['reference_cost']] for m,r in rep['official'].items()}
        eligible=speed>=2 and all(a>=.8 and delta<=.003 for a,delta in q.values())
        allvals[n]=dict(speedup=speed,official=q,eligible=eligible)
        if eligible:passed.append((np.mean([r['motor_cost'] for r in rep['official'].values()]),timing[n]['ms_per_control'],n))
    save(DEST/'native_candidate.json',dict(utc=now(),selected=min(passed)[2] if passed else None,all=allvals,timing=digest(DEST/'timing.json'),validation=digest(DEST/'validation/complete.json')))
    print('locked candidate',min(passed)[2] if passed else None,allvals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['validation','unseen','timing','candidate']);args=p.parse_args()
    if args.mode=='timing':benchmark()
    elif args.mode=='candidate':candidate()
    else:evaluate(args.mode)

