"""Distill held-out-stream-compatible 256-D causal anchor states from source RGB demonstrations."""
from datetime import datetime,timezone
import json
import numpy as np
import torch
from torch.nn import functional as F
from student import DATA,ROOT,MODES,SEEDS,SmallSurface,resize,digest

STEPS=1100
BATCH=12
WINDOW=24


def now():return datetime.now(timezone.utc).isoformat()


def save(path,value):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def split():
    return json.loads((DATA/'multichunk/cache/manifest.json').read_text())['splits']


def language():
    with np.load(DATA/'text_clip.npz') as f:
        mask=f['mask'][...,None]
        return torch.as_tensor((f['tokens']*mask).sum(1)/mask.sum(1),device='cuda',dtype=torch.float32)


def data_for(rows):
    images=np.load(DATA/'frames224/all_img.npy',mmap_mode='r')
    offsets={r['ep']:(r['start'],r['T']) for r in json.loads((DATA/'frames224/index.json').read_text())}
    bank=[]
    for row in rows:
        start,n=offsets[row['id']]
        rgb=np.stack([resize(im) for im in images[start:start+n]])
        with np.load(DATA/'multichunk/cache/episodes'/row['file']) as f:
            bank.append(dict(**row,rgb=rgb,z=torch.as_tensor(f['z'].astype('float32'),device='cuda'),
                             a=torch.as_tensor(f['a'],device='cuda'),q=torch.as_tensor(f['q'],device='cuda')))
    return bank


def batch_for(episodes,selection,starts):
    ids=np.arange(-16,WINDOW)[None]+np.array(starts)[:,None]
    ids=np.maximum(ids,0)
    selected=[episodes[int(i)] for i in selection]
    raw=torch.as_tensor(np.stack([e['rgb'][k] for e,k in zip(selected,ids)]),device='cuda')
    z=torch.stack([e['z'][k] for e,k in zip(selected,ids)])
    a=torch.stack([e['a'][k] for e,k in zip(selected,ids)])
    anchors=torch.stack([e['z'][0] for e in selected])
    return raw,torch.as_tensor(ids,device='cuda'),z,a,anchors,[e['task'] for e in selected]


def losses(net,words,batch,am,sd):
    image,t,gt,a,z0,task=batch;target=(gt-net.mean)/net.std
    z,act=net(image,words[task],t,z0)
    z=z[:,16:];act=act[:,16:];y=target[:,16:]
    basic=F.smooth_l1_loss(z,y)
    angles=1-F.cosine_similarity(z.flatten(0,1),y.flatten(0,1),dim=-1).mean()
    # Preserve phase-specific direction and size of real teacher movement over two lags.
    motion=z.new_zeros(())
    for lag in (1,4):
        dz=z[:,lag:]-z[:,:-lag];dy=y[:,lag:]-y[:,:-lag]
        length=dy.detach().norm(dim=-1).mean().clamp_min(.1)
        motion=motion+F.smooth_l1_loss(dz*12/length,dy*12/length)
    motor=F.smooth_l1_loss(act,((a[:,16:]-am)/sd).clamp(-7,7))
    combined=basic if net.mode=='latent_only' else basic+.15*angles+.18*motion+.18*motor
    return combined,[basic,angles,motion,motor]


@torch.no_grad()
def states(net,e,words,part=128):
    rgb=e['rgb'];v=[]
    for begin in range(0,len(rgb),part):
        raw=torch.as_tensor(rgb[begin:begin+part],device='cuda')[None]
        v.append(net.visual(raw))
    x=torch.cat(v,1);t=torch.arange(len(rgb),device='cuda')[None]
    z,a=net.mix_observations(x,net.goal(words[e['task']:e['task']+1]),t,e['z'][0:1])
    return z[0]*net.std+net.mean,a[0]


def validation(model,val,words,am,sd):
    metrics=[]
    with torch.no_grad():
        for e in val:
            z,a=states(model,e,words)
            err=((z-e['z'])/model.std).abs().mean()
            delta=(z[1:]-z[:-1])-(e['z'][1:]-e['z'][:-1])
            relative=delta.abs().mean()/(e['z'][1:]-e['z'][:-1]).abs().mean().clamp_min(.001)
            ae=(a-(e['a']-am)/sd).abs().mean()
            metrics.append([float(err),float(relative),float(ae)])
    return np.mean(metrics,0).tolist()


def fit(mode,seed,train,val,words,am,sd,mu,std):
    torch.manual_seed(seed);rng=np.random.default_rng(31396+seed)
    model=SmallSurface(mode).cuda();model.mean.copy_(mu);model.std.copy_(std)
    optim=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=.00009)
    best=float('inf');log=[];target=ROOT/'models'/f'{mode}_s{seed}.pt'
    for tick in range(1,STEPS+1):
        idx=rng.integers(len(train),size=BATCH)
        starts=[0 if rng.random()<.1 else int(rng.integers(len(train[i]['z'])-WINDOW+1)) for i in idx]
        loss,parts=losses(model,words,batch_for(train,idx,starts),am,sd)
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();sched.step()
        if tick%250==0 or tick==STEPS:print(mode,seed,tick,[round(float(v.detach()),3) for v in parts],flush=True)
        if tick in (STEPS//2,STEPS):
            model.eval()
            scores=validation(model,val,words,am,sd);log.append([tick,*scores])
            common=scores[0]+.15*scores[1]  # independent of supervised action head
            if common<best:
                temp=target.with_suffix('.part')
                torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},mode=mode,seed=seed,step=tick,
                                validation=scores),temp);temp.replace(target);best=common
            model.train()
    save(target.with_suffix('.json'),dict(sha256=digest(target),checkpoints=log,parameters=sum(p.numel() for p in model.parameters())))
    return digest(target)


def run():
    ROOT.mkdir(exist_ok=True);(ROOT/'models').mkdir(exist_ok=True);s=split();torch.set_float32_matmul_precision('high')
    foundation=ROOT/'foundation'
    plan=dict(manifest=digest(DATA/'multichunk/cache/manifest.json'),teacher='The frozen original task-conditioned causal 256-D camera/language surface',
              train=[r['id'] for r in s['train']],validation=[r['id'] for r in s['validation']],unseen_tasks=list(range(10)),
              modes=MODES,seeds=SEEDS,steps=STEPS,batch=BATCH,frames=WINDOW,warmup=16,lags=[0,1,2,4,8,16],
              input='Current exterior RGB, cached pooled CLIP instruction, exact known absolute tick. No proprioception, action or wrist view in the RGB student.',
              anchor_control='start_anchor alone uses one actual teacher z0 at episode start; report startup and amortized latency separately. language_clock sees instruction and tick only. frame has one view and the same parameters. latent_only trains the causal model on direct teacher latent regression alone.',
              weights='Huber latent error + .15 cosine + .18 two-lag displacement + .18 standardized command prediction; learning rate .0012 cosine to .00009.',
              checkpoints='Minimize held-out source full-history latent standardized MAE + .15*relative one-step error, all 131 source validation episodes, at fixed 550 or 1100 updates.',
              decisions='Freeze all small encoders and original pi0.5 ensemble weights/thresholds. Two queries per 16 executed commands. Compute exact teacher/student choice agreement, majority/marginal baselines and real frozen pi0.5 same-noise plan errors on existing independent 40 target windows. Additionally score all 16-step windows over 379 heldout demonstrations.',
              control='Full teacher every frame, stale teacher every 4,8,16,32,64 ticks and cached initial teacher only; compare thresholds under the same budget. Choose closest-cost stale-teacher baseline from source latency.',
              capacity='One 64px CNN, same frame/history readout width and weight shapes across modes.',
              candidate='For possible native use select among semantic_motion and start_anchor using only source validation, predesignated seed11. Require at least 2x measured full-teacher speed, >=80% exact agreement with each teacher head on the real validation windows, mean real pi0.5 command costs at most .003 above teacher for both heads. Break ties by mean validation motor cost, then latency. Report regardless of eligibility.',
              original_head_lock=digest(foundation/'heads/lock.json'),official_cost_protocol=digest(foundation/'protocol.json'),
              files={p.name:digest(p) for p in [ROOT/'code/student.py',ROOT/'code/train_student.py']})
    if (ROOT/'plan.json').exists() and json.loads((ROOT/'plan.json').read_text())!=json.loads(json.dumps(plan)):raise ValueError('Changed distillation protocol')
    save(ROOT/'plan.json',plan)
    train=data_for(s['train']);val=data_for(s['validation']);words=language()
    subset=torch.cat([e['z'][::8] for e in train]);mu=subset.mean(0);std=subset.std(0).clamp_min(.05)
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as p:
        am=torch.as_tensor(p['a_mean'],device='cuda');sd=torch.as_tensor(p['a_std'],device='cuda')
    hashes={}
    for seed in SEEDS:
        for mode in MODES:
            target=ROOT/'models'/f'{mode}_s{seed}.pt';receipt=target.with_suffix('.json')
            if receipt.exists() and json.loads(receipt.read_text())['sha256']==digest(target):hashes[target.name]=digest(target)
            else:hashes[target.name]=fit(mode,seed,train,val,words,am,sd,mu,std)
    save(ROOT/'freeze.json',dict(utc=now(),models=hashes,plan=digest(ROOT/'plan.json')))


if __name__=='__main__':run()

