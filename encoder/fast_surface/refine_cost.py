"""Train compact camera pixels through frozen routing and real pi0.5 refresh costs."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from student import DATA,ROOT,SEEDS,digest,resize
from train_student import language,save,now
from score_student import FOUND,heads,load_model,choice
from fit import probabilities

DEST=ROOT/'cost_refinement'


def bank_for(phase,words):
    protocol=json.loads((FOUND/'protocol.json').read_text())
    rows=[r for r in protocol['windows'] if r['split']==phase]
    source=DATA/'foundation_clock/windows'
    frames=np.load(DATA/'frames224/all_img.npy',mmap_mode='r')
    offsets={x['ep']:x['start'] for x in json.loads((DATA/'frames224/index.json').read_text())}
    images=[];ticks=[];z0=[];q=[];a=[];target=[];cost=[]
    for r in rows:
        with np.load(source/(r['name']+'.npz')) as f:
            n=int(r['frame']);t=np.maximum(np.arange(n-31,n+16),0)
            images.append(np.stack([resize(im) for im in frames[offsets[r['episode']]+t]]))
            q.append(f['q']);a.append(f['prev']);target.append(f['z'].astype('float32'));ticks.append(t)
        with np.load(DATA/'multichunk/cache/episodes'/f"episode_{r['episode']:06}.npz") as f:z0.append(f['z'][0].astype('float32'))
        with np.load(FOUND/'costs'/(r['name']+'.npz')) as f:cost.append(f['cost'].copy())
    put=lambda x:torch.as_tensor(np.stack(x),device='cuda')
    return dict(rgb=put(images),t=put(ticks),z0=put(z0),q=put(q),prev=put(a),z=put(target),c=put(cost),
                lang=words[[r['task'] for r in rows]],tasks=np.array([r['task'] for r in rows]),ids=[r['name'] for r in rows])


def outputs(net,router,bank,ix):
    zn,_=net(bank['rgb'][ix],bank['lang'][ix],bank['t'][ix],bank['z0'][ix]);zn=zn[:,16:]
    z=zn*net.std+net.mean
    logits=torch.stack([head.logits(z,bank['q'][ix],bank['prev'][ix])-th for head,th in router]).mean(0)
    relative=F.smooth_l1_loss(zn,(bank['z'][ix]-net.mean)/net.std)
    return logits,relative


@torch.no_grad()
def truth(router,bank):
    return torch.stack([h.logits(bank['z'],bank['q'],bank['prev'])-th for h,th in router]).mean(0)


@torch.no_grad()
def statistics(net,router,bank):
    raw=[];state=[]
    for k in range(0,len(bank['ids']),8):
        ix=torch.arange(k,min(k+8,len(bank['ids'])),device='cuda')
        y,s=outputs(net,router,bank,ix);raw.append(y);state.append(float(s)*len(ix))
    x=torch.cat(raw);ref=choice(truth(router,bank));selected=choice(x);idx=torch.arange(len(x),device='cuda')
    values=bank['c'][idx,selected];g=bank['tasks'];macro=np.array([float(values[g==task].mean()) for task in np.unique(g)])
    return dict(n=len(x),mean_cost=float(values.mean()),macro_cost=float(macro.mean()),teacher_agreement=float((ref==selected).float().mean()),
                latent_huber=sum(state)/len(x),fixed_cost=float(bank['c'][:,2].mean()),teacher_cost=float(bank['c'][idx,ref].mean()),
                calls=2,choices=(selected.cpu().numpy()+6).tolist(),costs=values.cpu().numpy().tolist())


def train():
    DEST.mkdir(exist_ok=True);out=DEST/'models';out.mkdir(exist_ok=True);freeze=json.loads((ROOT/'freeze.json').read_text());routes=heads()
    spec=dict(utc=now(),source_costs='Real 16-step two-call action-generation costs, train 240 source windows, calibration 54. All ten target tasks excluded. No physical equivalence claim is based on the imitation objective.',
              design='Start all sole-camera students at their frozen semantic_motion weights. Update all RGB weights through shared normalized latent Huber and frozen teacher causal logit matching. Only the credited arm additionally receives gradients through the expected motor costs of five possible launch ticks. Blocked arm computes same forward cost with that gradient stopped.',
              variants=['geometry','free'],seeds=SEEDS,steps=240,source_selection='Compare 0/80/160/240 on deterministic held-source motor macro cost, then teacher tick agreement, then latent Huber. Same candidate rule for both arms. No native deployment or changes to previous candidate lock.',
              reused='The full target-task identities and earlier motor cost comparisons have already been studied. These incremental comparisons are exploratory.',
              camera_freeze=digest(ROOT/'freeze.json'),router_lock=digest(FOUND/'heads/lock.json'),file=digest(DEST.parent/'code/refine_cost.py'))
    if (DEST/'plan.json').exists():
        spec['utc']=json.loads((DEST/'plan.json').read_text())['utc']
    save(DEST/'plan.json',spec);lang=language();tr=bank_for('train',lang);val=bank_for('calibration',lang)
    scale=torch.median(tr['c'].amax(1)-tr['c'].amin(1)).clamp_min(.003)
    normalized=(tr['c']-tr['c'].amin(1,keepdim=True))/scale
    hashes={}
    for mode,router in routes.items():
        for head,_ in router:
            head.requires_grad_(False)
            # This single-layer GRU has zero dropout. cuDNN requires training mode to retain input gradients.
            head.rnn.train()
        reference=truth(router,tr)
        for seed in SEEDS:
            for credit in ('blocked','credited'):
                name=f'{mode}_{credit}_s{seed}';path=out/f'{name}.pt'
                if path.with_suffix('.json').exists():hashes[path.name]=digest(path);continue
                net=load_model(f'semantic_motion_s{seed}',freeze).train()
                opt=torch.optim.AdamW(net.parameters(),lr=3e-5,weight_decay=.004);rng=np.random.default_rng(87492+seed)
                best=None;score_log=[];audit={}
                for step in range(241):
                    if step in (0,80,160,240):
                        stats=statistics(net.eval(),router,val);net.train()
                        score=(stats['macro_cost'],-stats['teacher_agreement'],stats['latent_huber'])
                        score_log.append(dict(step=step,**{k:v for k,v in stats.items() if k not in ('choices','costs')}))
                        if best is None or score<best:
                            best=score;tmp=path.with_suffix('.part')
                            torch.save(dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},seed=seed,step=step,
                                            mode='semantic_motion',router=mode,cost_gradient=credit,selection=score),tmp);tmp.replace(path)
                    if step==240:break
                    idx=rng.choice(len(tr['ids']),10,replace=False)
                    logit,latent=outputs(net,router,tr,idx)
                    loss_cost=(probabilities(logit)*normalized[idx]).sum(-1).mean()
                    imitation=F.smooth_l1_loss(logit,reference[idx])
                    loss=.6*latent+.25*imitation+.55*(loss_cost if credit=='credited' else loss_cost.detach())
                    if step==0:
                        weight=net.image[0].weight
                        audit['potential_cost_pixel_conv_gradient']=float(torch.autograd.grad(loss_cost,weight,retain_graph=True)[0].norm())
                        audit['applied_cost_gradient']=audit['potential_cost_pixel_conv_gradient'] if credit=='credited' else 0.
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                save(path.with_suffix('.json'),dict(validation=score_log,gradient=audit,sha256=digest(path)));hashes[path.name]=digest(path)
                print('refined',name,best,flush=True)
    save(DEST/'freeze.json',dict(utc=now(),plan=digest(DEST/'plan.json'),models=hashes,train_windows=len(tr['ids']),validation_windows=len(val['ids'])))


def test():
    freeze=json.loads((DEST/'freeze.json').read_text());base=json.loads((ROOT/'freeze.json').read_text());routes=heads();bank=bank_for('test',language());out={};diff={}
    for mode,router in routes.items():
        group={}
        for seed in SEEDS:
            warm=load_model(f'semantic_motion_s{seed}',base);group[f'warm_s{seed}']=statistics(warm,router,bank)
            for arm in ('blocked','credited'):
                key=f'{mode}_{arm}_s{seed}.pt';path=DEST/'models'/key
                if digest(path)!=freeze['models'][key]:raise ValueError(key)
                ck=torch.load(path,map_location='cuda',weights_only=True);warm.load_state_dict(ck['model'])
                group[f'{arm}_s{seed}']=dict(step=ck['step'],**statistics(warm,router,bank))
        vals={arm:np.mean([np.array(group[f'{arm}_s{s}']['costs']) for s in SEEDS],axis=0) for arm in ('warm','blocked','credited')}
        for ref in ['warm','blocked']:
            d=vals['credited']-vals[ref];task=bank['tasks'];mac=np.array([d[task==g].mean() for g in np.unique(task)])
            bs=np.random.default_rng(21963).choice(mac,(6000,len(mac))).mean(1)
            diff[f'{mode}_credited_minus_{ref}']=dict(macro=float(mac.mean()),cluster95=np.percentile(bs,[2.5,97.5]).tolist())
        out[mode]=group
    save(DEST/'test.json',dict(utc=now(),freeze=digest(DEST/'freeze.json'),tasks=bank['tasks'].tolist(),windows=bank['ids'],results=out,differences=diff))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['train','test']);args=p.parse_args();torch.set_float32_matmul_precision('high')
    if args.mode=='train':train()
    else:test()

