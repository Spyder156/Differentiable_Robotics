"""Evaluate exact restricted hindsight and sustained causal deployment on complete expert streams."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
from dense_model import BLOCK,FIRST,LAST,DenseModel,choose
from dense_train import checksum,setup,score_blocks,common_costs
from cost_curve import observed,reference_histories
from train import read_episodes,segment_costs


def hard_cuts(score,router,mode,threshold,schedule,best):
    n,T=score.shape;cuts=np.zeros((n,T),bool)
    for t in range(0,T,BLOCK):
        cuts[:,t]=True
        if schedule=='fixed10' or mode=='fixed':when=np.full(n,10)
        elif schedule=='best_constant':when=np.full(n,best)
        else:
            current=score[:,t:t+BLOCK];current=F.pad(current,(0,BLOCK-current.shape[1]));when=choose(router.hazards(current),threshold).cpu().numpy()
        ok=np.flatnonzero(t+when<T);cuts[ok,t+when[ok]]=True
    return cuts


@torch.inference_mode()
def sustained(router,content,ck,data,pol,dec,norm):
    episodes=[];rng=np.random.default_rng(8201)
    for i in range(0,len(data),10):
        es=data[i:i+10];z,q,a,rh=observed(router,es);h=rh if content is router else content.sequence(z,q,F.pad(a[:,:-1],(0,0,1,0)))[0];score=router.scores(rh,'free' if ck['mode']=='free' else 'geometry');rr=[dict(episode=e['id'],task=e['task'],frames=len(e['a']),arms={}) for e in es]
        schedules=['fixed10'] if ck['mode']=='fixed' else ['learned','fixed10','best_constant']
        for name in schedules:
            cuts=hard_cuts(score,router,ck['mode'],ck['threshold'],name,ck['cal']['best_constant']);pred,_=segment_costs(content,pol,dec,es,[0]*len(es),z,h,a,cuts,1,norm,rng,False)
            for j,(r,e) in enumerate(zip(rr,es)):
                n=len(e['a']);starts=np.flatnonzero(cuts[j,:n]);k=n//BLOCK
                counts=cuts[j,:k*BLOCK].reshape(k,BLOCK).sum(1);assert np.all(counts==2)
                r['arms'][name]=dict(mae=float(pred[j,:n].mean()),calls=len(starts),starts=starts.tolist())
        episodes.extend(rr)
    return episodes


def stats(values,task,weight=None):
    g=np.unique(task);w=np.ones(len(task)) if weight is None else np.array(weight);macro=np.array([np.average(values[task==t],weights=w[task==t]) for t in g]);return dict(average=float(np.average(values,weights=w)),macro=float(macro.mean()),by_task=macro.tolist())


def diff(a,b):
    d=np.array(a['by_task'])-np.array(b['by_task']);rng=np.random.default_rng(71291);draw=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);return dict(task_macro=float(d.mean()),cluster95=np.percentile(draw,[2.5,97.5]).tolist())


def summary(root):
    out=root/'results';metrics={};durations={};std={};nblocks=0;nframes=0
    for line in ('isolation','joint'):
        for mode in ('fixed','geometry','free'):
            family=f'{line}_{mode}';seeds=[11] if line=='isolation' and mode=='fixed' else [11,22,33];points=[];rollouts=[];cuts=[];oracles=[]
            for seed in seeds:
                prefix=out/line/f'{mode}_s{seed}'
                with np.load(prefix.with_suffix('.npz')) as f:
                    curve=f['curve'];info=f['info'];idx=f['cut'];r=np.arange(len(curve));best=int(f['best_constant']);task=info[:,1];nblocks=len(task);oracle=curve.argmin(1)+FIRST;cuts.extend(idx.tolist());oracles.extend(oracle.tolist());points.append(dict(learned=curve[r,idx-FIRST],fixed10=curve[:,10-FIRST],best_constant=curve[:,best-FIRST],oracle=curve.min(1),uniform=curve.mean(1)))
                episodes=json.loads(prefix.with_suffix('.json').read_text());w=np.array([r['frames'] for r in episodes]);et=np.array([r['task'] for r in episodes]);nframes=int(w.sum());schedules=episodes[0]['arms'];rollouts.append({arm:np.array([e['arms'][arm]['mae'] for e in episodes]) for arm in schedules})
            for key in points[0]:metrics[family+'_menu_'+key]=stats(np.mean([v[key] for v in points],0),task)
            for key in rollouts[0]:metrics[family+'_sustained_'+key]=stats(np.mean([v[key] for v in rollouts],0),et,w)
            durations[family]=dict(learned=np.bincount(cuts,minlength=16)[FIRST:].tolist(),oracle=np.bincount(oracles,minlength=16)[FIRST:].tolist());std[family]=[float(np.mean(v['learned'])) for v in points]
    comparisons={}
    for line in ('isolation','joint'):
        for mode in ('geometry','free'):
            name=f'{line}_{mode}';pairs=[('menu_learned','menu_fixed10'),('menu_learned','menu_best_constant'),('menu_oracle','menu_fixed10'),('sustained_learned','sustained_fixed10'),('sustained_learned','sustained_best_constant')]
            for a,b in pairs:comparisons[name+'_'+a+'_minus_'+b]=diff(metrics[name+'_'+a],metrics[name+'_'+b])
        for subset in ('menu','sustained'):
            a=f'{line}_geometry_{subset}_learned';b=f'{line}_free_{subset}_learned';comparisons[a+'_minus_'+b]=diff(metrics[a],metrics[b]);b=f'{line}_fixed_{subset}_fixed10';comparisons[a+'_minus_'+b]=diff(metrics[a],metrics[b])
    (out/'summary.json').write_text(json.dumps(dict(blocks=nblocks,frames_in_complete_blocks=nblocks*BLOCK,sustained_frames=nframes,metrics=metrics,paired=comparisons,histograms=durations,seed_menu_l1=std),indent=2))


def run(action_root,root):
    torch.set_float32_matmul_precision('high');meta=json.loads((action_root/'cache/manifest.json').read_text());base,pol,dec,norm=setup(action_root);data=read_episodes(action_root/'cache',meta['splits']['unseen'],min_length=20);reference_histories(data,base,pol);common_costs(data,base,pol,dec,norm)
    for line in ('isolation','joint'):
        folder=root/'models'/line;lock=json.loads((folder/'freeze.json').read_text());out=root/'results'/line;out.mkdir(exist_ok=True,parents=True)
        for file,sha in lock['models'].items():
            path=folder/file;assert checksum(path)==sha;ck=torch.load(path,weights_only=True,map_location='cuda');net=DenseModel().cuda().eval();net.load_state_dict(ck['net']);prefix=out/path.stem
            if not prefix.with_suffix('.npz').exists():
                logits,cost,info=score_blocks(net,ck['mode'],line,data,pol,dec,norm);cuts=torch.full((len(cost),),10) if ck['mode']=='fixed' else choose(logits,ck['threshold']);np.savez_compressed(prefix.with_suffix('.npz'),logits=logits.numpy(),curve=cost.numpy(),info=info,cut=cuts.numpy(),best_constant=ck['cal']['best_constant'])
            if not prefix.with_suffix('.json').exists():
                records=sustained(net,base if line=='isolation' else net,ck,data,pol,dec,norm);temp=prefix.with_suffix('.part');temp.write_text(json.dumps(records,allow_nan=False));temp.replace(prefix.with_suffix('.json'))
            print('evaluated',line,file,flush=True)
    summary(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action_root',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.action_root,a.root)
