"""Fit an exterior camera encoder with synchronized wrist supervision and matched controls."""
import copy
from datetime import datetime, timezone
import io
import json
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from camera import DATA, ROOT, MODES, SEEDS, Camera, Prefix, TrainingHeads, backbone, digest, shifted

STEPS = 500
BATCH_EPISODES = 6
RESERVED = [19,29,39]


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path,value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def plan():
    manifest=DATA/'multichunk/cache/manifest.json'
    splits=json.loads(manifest.read_text())['splits']
    train=[r for r in splits['train'] if r['task'] not in RESERVED]
    val=[r for r in splits['validation'] if r['task'] in RESERVED]
    spec=dict(utc=now(),manifest_sha256=digest(manifest),train=train,validation=val,
              source_excluded_task_ids=RESERVED,heldout_task_ids=list(range(10)),
              modes=MODES,seeds=SEEDS,updates=STEPS,batch_episodes=BATCH_EPISODES,
              samples='2 random progress halves per demo, t/t+1/t+3; actual synchronized frame_index and task_index',
              native='Existing jaw/arm vs nuisance calibration; fresh tasks 1,7 each of four suites; init IDs 18,46, 16 scenes. No selection on physical scores.',
              selection='Best common-source held-out-task motor+semantic+jitter validation loss at 250 or 500 updates. Identical criterion omits view alignment. Deploy single exterior RGB.',
              losses=dict(semantic=1.,inverse=.60,jitter=.45,cross_context=.15,cross_change=.12),
              external_teacher='Original frozen DINO final block with deterministic random 64 CLS +16x8 pooled patch readout; zero-initialized residual. No pre-fitted input projections.',
              physical_endpoints=['tick8 close/nuisance','tick8 translation/nuisance','balanced 3way accuracy'],
              probes='Matched 64-component causal motor readout and twin held-color identity, using separate existing probe protocol.',
              files={p.name:digest(p) for p in [ROOT/'code/camera.py',ROOT/'code/train_views.py']})
    if (ROOT/'plan.json').exists():
        prev=json.loads((ROOT/'plan.json').read_text());spec['utc']=prev['utc']
        if prev!=json.loads(json.dumps(spec)):raise RuntimeError('Protocol checksum or parameters changed.')
    save_json(ROOT/'plan.json',spec)
    return train,val


def resize_image(value):
    with Image.open(io.BytesIO(value['bytes'])) as image:
        return np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BICUBIC))


def build(rows, prefix, teacher, label):
    path=DATA/'data/libero_full/data'
    columns=['image','wrist_image','actions','state','frame_index','episode_index','task_index']
    hs=torch.empty((len(rows),2,4,257,768),dtype=torch.float16)
    aux={k:[] for k in ('exo','wrist','single','target')}
    examples=[]; indices=[]
    for j,row in enumerate(rows):
        eid=row['id'];f=path/f'chunk-{eid//1000:03}'/f'episode_{eid:06}.parquet'
        t=pq.read_table(f,columns=columns)
        rng=np.random.default_rng(185711+eid);mid=t.num_rows//2
        ts=[int(rng.integers(0,mid-3)),int(rng.integers(mid,t.num_rows-3))]
        indices.append([eid,*ts])
        idx=np.array([[s,s+1,s+3] for s in ts]).ravel()
        sample=t.take(idx).to_pydict()
        if sample['frame_index']!=idx.tolist() or set(sample['episode_index'])!={eid} or set(sample['task_index'])!={row['task']}:
            raise ValueError(f'Timestamp/identity mismatch episode {eid}')
        ex=np.stack([resize_image(x) for x in sample['image']]).reshape(2,3,224,224,3)
        wr=np.stack([resize_image(x) for x in sample['wrist_image']]).reshape(ex.shape)
        xy=[(1,0),(0,-1),(-2,0),(0,2)][j%4]
        jitter=np.stack([shifted(x,*xy) for x in ex.reshape(-1,224,224,3)]).reshape(ex.shape)
        if j<3:examples.append((ex.copy(),wr.copy(),idx.copy(),eid))
        with torch.no_grad():
            h=prefix(np.concatenate([ex,jitter,wr],axis=0).reshape(-1,224,224,3))
            feats=teacher(h).reshape(3,2,3,192).half().cpu()
            hs[j,:,:3]=h[:6].reshape(2,3,257,768).half().cpu()
            hs[j,:,3]=h[[6,9]].half().cpu()
        for key,v in zip(('exo','single','wrist'),feats):aux[key].append(v)
        a=np.array(t['actions'].to_pylist());q=np.array(t['state'].to_pylist())
        aux['target'].append(torch.tensor(np.stack([np.concatenate((a[s:s+3].mean(0),q[s+3]-q[s])) for s in ts]),dtype=torch.float32))
        if (j+1)%100==0:print('loaded source camera pairs',label,j+1,len(rows),flush=True)
    save_json(ROOT/f'{label}_frames.json',indices)
    for j,(ex,wr,idx,eid) in enumerate(examples):
        np.savez_compressed(ROOT/f'{label}_example{j}.npz',exo=ex,wrist=wr,t=idx,episode=eid)
    return dict(hidden=hs,**{key:torch.stack(seq).cuda().float() for key,seq in aux.items()})


def contrastive(pred,y):
    pred=F.normalize(pred.float(),dim=-1);y=F.normalize(y.float(),dim=-1)
    sim=pred@y.T/.15
    i=torch.arange(len(pred),device=pred.device)
    return (F.cross_entropy(sim,i)+F.cross_entropy(sim.T,i))*.5


def get_losses(student,heads,bank,ids,mode,stats):
    h=bank['hidden'][ids].cuda().flatten(0,2)
    y=student(h).reshape(-1,4,192)
    base=bank['exo'][ids].reshape(-1,3,192)
    target=bank['single' if mode=='single' else 'wrist'][ids]
    if mode=='shuffled':target=target.flip(1)  # opposite progress half of the same demonstration
    target=target.reshape(-1,3,192)
    truth=(bank['target'][ids].reshape(-1,15)-stats['mu'])/stats['sd']
    normalized=(y-stats['exo_mean'])/stats['exo_sd']
    delta=normalized[:,2]-normalized[:,0]
    ztrue=(target-stats['target_mean'])/stats['target_sd']
    loss_sem=F.smooth_l1_loss((y[:,:3]-base)/stats['exo_sd'],torch.zeros_like(base))
    jitter=(normalized[:,3]-normalized[:,0]).square().mean()
    motor=F.smooth_l1_loss(heads.motor(torch.cat((normalized[:,0],delta),-1)),truth.clamp(-7,7))
    view=contrastive(heads.view(normalized[:,0]),ztrue[:,0])
    change=contrastive(heads.dynamic(delta),ztrue[:,2]-ztrue[:,0])
    common=loss_sem+.60*motor+.45*jitter
    return common+.15*view+.12*change, common, [loss_sem,motor,jitter,view,change]


def fit(train,val,template,mode,seed):
    rng=np.random.default_rng(33107+seed);torch.manual_seed(seed)
    net=copy.deepcopy(template).requires_grad_(True).train()
    heads=TrainingHeads().cuda()
    opt=torch.optim.AdamW([dict(params=net.block.parameters(),lr=8e-6),
                          dict(params=net.norm.parameters(),lr=8e-6),
                          dict(params=net.residual.parameters(),lr=2e-4),
                          dict(params=heads.parameters(),lr=3e-4)],weight_decay=.01)
    tr=train['target'].reshape(-1,15);ex=train['exo'].reshape(-1,192)
    target=train['single' if mode=='single' else 'wrist'].reshape(-1,192)
    stats=dict(mu=tr.mean(0),sd=tr.std(0).clamp_min(.0004),exo_mean=ex.mean(0),exo_sd=ex.std(0).clamp_min(.03),
               target_mean=target.mean(0),target_sd=target.std(0).clamp_min(.03))
    log=[];best=float('inf');record={};name=f'{mode}_s{seed}'
    for it in range(1,STEPS+1):
        ids=rng.choice(len(train['hidden']),BATCH_EPISODES,replace=False)
        total,common,terms=get_losses(net,heads,train,ids,mode,stats)
        opt.zero_grad(set_to_none=True)
        if it==1:
            parameter=next(net.block.attention.q_proj.parameters())
            record['gradient_norm']={k:float(torch.autograd.grad(v,parameter,retain_graph=True)[0].norm()) for k,v in zip(('semantic','motor','nuisance','cross_context','cross_change'),terms)}
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(heads.parameters()),1.)
        opt.step()
        if it%50==0:print(name,it,[round(float(v.detach()),4) for v in terms],flush=True)
        if it in (STEPS//2,STEPS):
            scores=[]
            with torch.no_grad():
                net.eval()
                for start in range(0,len(val['hidden']),BATCH_EPISODES):
                    ix=np.arange(start,min(start+BATCH_EPISODES,len(val['hidden'])))
                    _,com,ls=get_losses(net,heads,val,ix,mode,stats)
                    scores.append([len(ix),float(com),*[float(v) for v in ls]])
                net.train()
            vals=np.array(scores);avg=np.average(vals[:,1:],weights=vals[:,0],axis=0)
            log.append([it,*avg.tolist()])
            if avg[0]<best:
                best=avg[0];record['selected']=it
                dest=ROOT/'models'/f'{name}.pt';tmp=dest.with_suffix('.part')
                torch.save(dict(vision={k:v.detach().cpu() for k,v in net.state_dict().items()},seed=seed,mode=mode,step=it),tmp)
                tmp.replace(dest)
    save_json(ROOT/'models'/f'{name}.json',dict(**record,validation=log,sha256=digest(dest),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)))
    return digest(dest)


def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'models').mkdir(exist_ok=True)
    train,val=plan();torch.set_float32_matmul_precision('high')
    base=backbone();template=Camera(base).cuda().eval();prefix=Prefix(base)
    tr=build(train,prefix,template,'train');va=build(val,prefix,template,'validation')
    del prefix,base
    hashes={}
    for seed in SEEDS:
        for mode in MODES:
            hashes[f'{mode}_s{seed}']=fit(tr,va,template,mode,seed)
    save_json(ROOT/'freeze.json',dict(utc=now(),models=hashes,plan=digest(ROOT/'plan.json'),
                                     train=len(train),validation=len(val),true_timestamps_per_episode=6))


if __name__=='__main__':main()

