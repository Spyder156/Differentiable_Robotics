"""Fit action-driven camera worlds on genuine, registered interventions from source tasks."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from straight_model import World,curvature,guards
from guarded import moment_distance
from train import atomic,sha


class Bank:
    def __init__(self,root,part):
        spec=json.loads((root/'protocol.json').read_text())
        self.rows=[r for r in spec['rows'] if r['split']==part]
        keys=['hist','future','history_actions','actions','q']
        values={k:[] for k in keys}
        for r in self.rows:
            with np.load(root/'features'/(r['key']+'.npz')) as f:
                for k in keys:values[k].append(f[k])
        self.values={k:torch.from_numpy(np.stack(v)).cuda().float() for k,v in values.items()}

    def get(self,ids):
        return [self.values[k][ids] for k in ('hist','future','history_actions','actions','q')]


def encode(net,hist,future,history_actions,commands,norm):
    b,k,n,_,_=future.shape
    past=net.encoder(hist);goal=net.encoder(future)
    def packed(a):
        a=((a-norm[0])/norm[1]).reshape(*a.shape[:-2],28)
        return torch.cat([a,torch.ones_like(a[...,:1])],-1)
    h=None
    prev=packed(history_actions.reshape(b,3,4,7))
    for t in range(3):_,h=net.advance(past[:,t],prev[:,t],h)
    w=past.shape[-1];h=h.reshape(b,17,-1)[:,None].expand(-1,k,-1,-1).reshape(b*k*17,-1).contiguous()
    state=past[:,-1,None].expand(-1,k,-1,-1).reshape(b*k,17,w)
    a=packed(commands[:,:,None,:].expand(-1,-1,4,-1)).reshape(b*k,29)
    preds=[]
    for _ in range(n):
        state,h=net.advance(state,a,h);preds.append(state.reshape(b,k,17,w))
    return past,goal,torch.stack(preds,2)


def energy(pred,goal,origin):
    # Full spatial score on actual motion; initial position cancels in same-prefix comparisons.
    d=pred-origin;g=goal-origin
    return (d[:,:,None]-g[:,None,:]).square().mean((-1,-2))


def contrastive(pred,goal,origin,kind):
    # Predicted/target branch axis order is the same for all scenes and both mechanisms.
    b,k=pred.shape[:2];idx=torch.arange(k,device=pred.device)
    p=pred-origin;g=(goal-origin).detach();scale=g.square().mean((1,2,3),keepdim=True).clamp_min(1e-4)
    costs=(p[:,:,None]-g[:,None,:]).square().mean((-1,-2))/scale.reshape(b,1,1)
    if kind=='unpaired':
        # Keep every true match in its original scene. Draw the wrong action effects from
        # a different physical state; preserve action identities and preserve matrix shape.
        other=p.roll(1,dims=0)
        off=(other[:,:,None]-g[:,None,:]).square().mean((-1,-2))/scale.reshape(b,1,1)
        eye=torch.eye(k,dtype=torch.bool,device=p.device)[None];costs=torch.where(eye,costs,off)
    return F.cross_entropy((-costs/.3).transpose(1,2).reshape(b*k,k),idx.repeat(b))


@torch.inference_mode()
def assess(net,bank,norm):
    rows=[];net.eval()
    for start in range(0,len(bank.rows),8):
        ids=np.arange(start,min(start+8,len(bank.rows)))
        hist,goal,prev,action,q=bank.get(ids);past,z,pred=encode(net,hist,goal,prev,action,norm)
        for i,ii in enumerate(ids):
            origin=past[i:i+1,-1,None];cost=energy(pred[i:i+1,:,-1],z[i:i+1,:,-1],origin)[0]
            selected=cost.argmin(0);g=torch.arange(len(selected),device=selected.device)
            jaw=1000*(q[i,:,-1,6]-q[i,:,-1,7]);eef=1000*q[i,:,-1,:3]
            ranks=(cost<cost[g,g][None]).sum(0)+1
            rows.append(dict(key=bank.rows[ii]['key'],task=bank.rows[ii]['task'],suite=bank.rows[ii]['suite'],choice=selected.cpu().tolist(),
                             correct=float((selected==g).float().mean()),rank=float(ranks.float().mean()),eef_mm=float((eef[selected]-eef).norm(dim=1).mean()),
                             jaw_mm=float((jaw[selected]-jaw).abs().mean()),latent_costs=cost.cpu().tolist(),
                             actual_eef_effect_mm=(eef-eef[:1]).norm(dim=1).cpu().tolist(),actual_jaw_effect_mm=(jaw-jaw[:1]).abs().cpu().tolist()))
    net.train();return rows


def summary(rows):
    tasks=sorted({(r['suite'],r['task']) for r in rows})
    x=np.array([[np.mean([r[k] for r in rows if (r['suite'],r['task'])==task]) for k in ['correct','rank','eef_mm','jaw_mm']] for task in tasks])
    rng=np.random.default_rng(11549);boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(tasks=tasks,macro=x.mean(0).tolist(),task_means=x.tolist(),interval=np.percentile(boot,[2.5,97.5],axis=0).tolist())


def run(root,base,steps):
    out=root/'models';out.mkdir(exist_ok=True);lock=root/'training.json'
    design=dict(cohort=sha(root/'protocol.json'),source='240 shared start states, seven actual action outcomes, measured images only as encoder input; identical matching teacher state features for all training arms. Calibrated on 60 other states, no test exposed until all nine checkpoints fixed.',arms=['demo_only','factual','unpaired','paired'],seeds=[11,22,33],control='Factual-only=branch MSE. Paired=correct seven candidate/goal assignments in one native state. Unpaired=identical positive and seven responses with incorrect commands from a different native state, same number of model forwards. Both use identical full regional distance, weight and optimizer.',steps=steps,batch=8,method_sha=sha(Path(__file__)))
    if lock.exists():assert json.loads(lock.read_text())==design
    else:atomic(lock,design)
    while not (root/'features_train.complete').exists():time.sleep(10)
    b=Bank(root,'train');v=Bank(root,'validation')
    for seed in design['seeds']:
        warm=base/'guarded/models'/f'small_straight_{seed}.pt';ck=torch.load(warm,map_location='cuda',weights_only=True);norm=ck['action_norm']
        for kind in design['arms']:
            key=f'{kind}_{seed}';out_ck=out/(key+'.pt');receipt=out/(key+'.json')
            if receipt.exists():assert sha(out_ck)==json.loads(receipt.read_text())['sha256'];continue
            torch.manual_seed(seed);gen=np.random.default_rng(66190+seed);net=World(False).cuda();net.load_state_dict(ck['world'])
            opt=torch.optim.AdamW(net.parameters(),lr=.00018,weight_decay=.002);histories=[];t0=time.monotonic();best=None;bestscore=-np.inf
            if kind!='demo_only':
                for step in range(1,steps+1):
                    ids=gen.choice(len(b.rows),size=8,replace=False)
                    hh,ff,aa,cc,_=b.get(ids);past,goal,pred=encode(net,hh,ff,aa,cc,norm)
                    factual=F.mse_loss(pred,goal.detach())
                    origin=past[:,-1,None];adv=contrastive(pred[:,:,-1],goal[:,:,-1],origin,kind)
                    # Anchor scene and region identity in all arms; the factual term is
                    # present for every measured outcome even in discriminative variants.
                    views=torch.cat([past,goal.flatten(1,2)],1);ref=torch.cat([hh,ff.flatten(1,2)],1)
                    regularizer=guards(views,ref)+.15*moment_distance(views[:,:,0],ref[:,:,0])
                    geo=curvature(past[:,:,0])
                    loss=factual+regularizer+.06*geo+(.12*adv if kind!='factual' else 0)
                    if not torch.isfinite(loss):raise ValueError((key,step))
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    if step in [250,750,1500,steps]:
                        val=summary(assess(net,v,norm));score=val['macro'][0]
                        histories.append(dict(step=step,macro=val['macro']))
                        if score>bestscore:
                            bestscore=score;best={k:t.detach().cpu().clone() for k,t in net.state_dict().items()};beststep=step
                        print(key,step,val['macro'],flush=True)
                net.load_state_dict(best)
            else:beststep=0;histories=[dict(step=0,macro=summary(assess(net,v,norm))['macro'])]
            tmp=out_ck.with_suffix('.part');torch.save(dict(large=False,world=net.state_dict(),encoder=net.encoder.state_dict(),seed=seed,initial=sha(warm),action_norm=norm),tmp);tmp.replace(out_ck)
            atomic(receipt,dict(sha256=sha(out_ck),source_protocol=sha(lock),selected=beststep,history=histories,seconds=time.monotonic()-t0))
    frozen={p.stem:sha(p) for p in sorted(out.glob('*.pt'))};assert len(frozen)==12;atomic(root/'models_frozen.json',frozen)
    while not (root/'features_novel.complete').exists():time.sleep(10)
    test=Bank(root,'novel');results={}
    for key in frozen:
        ck=torch.load(out/(key+'.pt'),weights_only=True,map_location='cuda');net=World().cuda();net.load_state_dict(ck['world'])
        rows=assess(net,test,ck['action_norm']);results[key]=dict(rows=rows,summary=summary(rows));print('novel',key,results[key]['summary']['macro'],flush=True)
    atomic(root/'novel.json',dict(freeze=sha(root/'models_frozen.json'),results=results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('--steps',type=int,default=2500);a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.base,a.steps)

