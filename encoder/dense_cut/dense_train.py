"""Train exact dense-regret causal routers with frozen or jointly optimized destination content."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from anchor import BASE,components
from multichunk import Mixer
from train import read_episodes
from cost_curve import curves,observed,reference_histories,window_context
from dense_model import BLOCK,FIRST,LAST,DenseModel,choose,stopping_loss


def checksum(p):return sha256(p.read_bytes()).hexdigest()


def setup(action_root):
    ck=action_root/'models/geometry_s11.pt';base=Mixer().cuda().eval();base.load_state_dict(torch.load(ck,weights_only=True,map_location='cuda')['model']);base.requires_grad_(False);pol,dec=components('cuda');norm={k:torch.tensor(v,device='cuda').float() for k,v in dict(np.load(BASE/'norm.npz')).items()};return base,pol,dec,norm


def complete(episodes):return [(i,s) for i,e in enumerate(episodes) for s in range(0,len(e['a'])-BLOCK+1,BLOCK)]


@torch.inference_mode()
def common_costs(data,base,pol,dec,norm):
    for start in range(0,len(data),16):
        es=data[start:start+16];_,_,_,h=observed(base,es)
        for j,e in enumerate(es):e['h0']=h[j,:len(e['a'])].clone()
    windows=complete(data)
    for e in data:e['curve']=e['z'].new_empty((len(e['z'])//BLOCK,LAST-FIRST+1))
    for start in range(0,len(windows),36):
        sample=windows[start:start+36];es=[data[i] for i,s in sample];ss=[s for i,s in sample];h=torch.stack([e['h0'][s:s+BLOCK] for e,s in zip(es,ss)]);cost=curves(base,pol,dec,es,ss,h,norm,True)
        for j,(e,s) in enumerate(zip(es,ss)):e['curve'][s//BLOCK]=cost[j]
    for e in data:del e['h0']


@torch.inference_mode()
def score_blocks(net,mode,line,episodes,pol,dec,norm):
    all_logits=[];all_cost=[];info=[]
    for start in range(0,len(episodes),12):
        es=episodes[start:start+12];_,_,_,h=observed(net,es);score=net.scores(h,'free' if mode=='free' else 'geometry');windows=complete(es)
        for off in range(0,len(windows),40):
            sample=windows[off:off+40];ee=[es[i] for i,s in sample];ss=[s for i,s in sample];sw=torch.stack([score[i,s:s+BLOCK] for i,s in sample]);all_logits.append(net.hazards(sw).cpu())
            if line=='isolation':cost=torch.stack([es[i]['curve'][s//BLOCK] for i,s in sample])
            else:cost=curves(net,pol,dec,ee,ss,torch.stack([h[i,s:s+BLOCK] for i,s in sample]),norm)
            all_cost.append(cost.cpu());info.extend([(es[i]['id'],es[i]['task'],s) for i,s in sample])
    return torch.cat(all_logits),torch.cat(all_cost),np.array(info)


def calibrate(logits,curve,info,mode):
    task=torch.from_numpy(info[:,1]);groups=task.unique();r=torch.arange(len(curve));candidates=[0.] if mode=='fixed' else np.r_[-20.,np.linspace(-6,6,97),20.];rank=[]
    for threshold in candidates:
        c=torch.full((len(curve),),10) if mode=='fixed' else choose(logits,float(threshold));v=curve[r,c-FIRST];macro=float(torch.stack([v[task==g].mean() for g in groups]).mean());rank.append((macro,abs(threshold),float(threshold)))
    _,_,best=min(rank);cost=torch.stack([curve[task==g].mean(0) for g in groups]).mean(0);clock=int(cost.argmin())+FIRST
    return best,dict(task_macro_cost=min(rank)[0],best_constant=clock,validation_blocks=len(curve),range=[FIRST,LAST])


def run(action_root,root,steps):
    root.mkdir(exist_ok=True);meta=json.loads((action_root/'cache/manifest.json').read_text());motor_path=action_root/'models/geometry_s11.pt';base,pol,dec,norm=setup(action_root);torch.set_float32_matmul_precision('high')
    plan=dict(utc_topic='exhaustive paired 20-tick menu after forecast and original representation experiments',manifest=checksum(action_root/'cache/manifest.json'),motor=checksum(motor_path),seeds=[11,22,33],steps=steps,window=BLOCK,allowed=list(range(FIRST,LAST+1)),families=['isolation','joint'],budgets='two launches per complete 20-tick block, one at phase0 and one in 5..15',label='True frozen feedback-decoder normalized action L1 at each of eleven splits; actual second start, new context and regenerated destination. The planner sees real earlier fixed-motor tokens and the first regenerated token.',calibration='Threshold minimizes source-validation macro task loss; competing best static clock selected on the same validation tasks.',evaluation='All full nonoverlapping blocks canonical fixed-history menu for exact restricted oracle, plus full episode recurrent replays with each policy own token history. Native confirmatory status exploratory on prespecified fresh seeds.')
    planpath=root/'plan.json'
    if planpath.exists() and json.loads(planpath.read_text())!=plan:raise ValueError('Plan changed')
    planpath.write_text(json.dumps(plan,indent=2));train=read_episodes(action_root/'cache',meta['splits']['train'],min_length=20);val=read_episodes(action_root/'cache',meta['splits']['validation'],min_length=20)
    for tag,data in [('train',train),('validation',val)]:
        reference_histories(data,base,pol);common_costs(data,base,pol,dec,norm);print('curves',tag,len(complete(data)),flush=True)
    for line in ['isolation','joint']:
        out=root/'models'/line;out.mkdir(exist_ok=True,parents=True);hashes={}
        for seed in plan['seeds']:
            for mode in ['fixed','geometry','free']:
                if line=='isolation' and mode=='fixed' and seed!=11:continue
                target=out/f'{mode}_s{seed}.pt'
                if target.exists():hashes[target.name]=checksum(target);continue
                torch.manual_seed(seed);net=DenseModel().cuda();rng=np.random.default_rng(seed+24113)
                if line=='joint':net.load_state_dict(base.state_dict(),strict=False)
                opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.005);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006);log=[]
                for i in range(1,steps+1 if line=='joint' or mode!='fixed' else 1):
                    ee=[train[k] for k in rng.integers(len(train),size=12)];ss=[BLOCK*int(rng.integers(len(e['a'])//BLOCK)) for e in ee];h,score=window_context(net,ee,ss,mode);curve=torch.stack([e['curve'][s//BLOCK] for e,s in zip(ee,ss)]) if line=='isolation' else curves(net,pol,dec,ee,ss,h,norm);values=net.hazards(score)
                    if mode=='fixed':loss=curve[:,10-FIRST].mean()
                    else:loss,_,_=stopping_loss(values,curve)
                    if line=='joint':loss=loss+.12*curve.mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();scheduler.step()
                    if i%150==0:log.append([i,float(loss.detach())]);print(line,mode,seed,i,log[-1][-1],flush=True)
                vl,vc,info=score_blocks(net.eval(),mode,line,val,pol,dec,norm);threshold,cal=calibrate(vl,vc,info,mode);temp=target.with_suffix('.part');torch.save(dict(net=net.cpu().state_dict(),mode=mode,seed=seed,line=line,threshold=threshold,cal=cal,steps=steps if not (line=='isolation' and mode=='fixed') else 0,common_motor=plan['motor']),temp);temp.replace(target);hashes[target.name]=checksum(target)
                target.with_suffix('.json').write_text(json.dumps(dict(calibration=cal,threshold=threshold,sha256=hashes[target.name],training=log),indent=2))
        lock=out/'freeze.json';tmp=lock.with_suffix('.part');tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),models=hashes,shared_motor=plan['motor'],plan=checksum(planpath),source={s:checksum(Path(__file__).with_name(s)) for s in ['dense_model.py','dense_runtime.py','cost_curve.py','dense_train.py']}),indent=2));tmp.replace(lock);print('sealed',line,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action_root',type=Path);p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=900);a=p.parse_args();run(a.action_root,a.root,a.steps)
