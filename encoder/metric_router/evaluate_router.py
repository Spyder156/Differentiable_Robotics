"""Compare visual routes with the motor, candidate actions and planner budget held fixed."""
import argparse
import json
from pathlib import Path
from importlib.util import find_spec
import sys

# The visual and motor studies both have a train.py. The dense curve imports the motor trainer.
sys.path.insert(0, str(Path(find_spec("multichunk").origin).parent))

import numpy as np
import torch
from torch.nn import functional as F
from cost_curve import observed,reference_histories
from dense_evaluate import diff,hard_cuts,stats
from dense_model import BLOCK,FIRST,choose
from dense_train import checksum,common_costs,setup
from fit_router import add_visual,block_scores,context
from metric_router import BoundaryRouter,RawProjection
from train import read_episodes,segment_costs


def transplant(info,choices):
    donor=np.arange(len(choices))
    for t in np.unique(info[:,1]):
        group=np.flatnonzero(info[:,1]==t);donor[group]=np.roll(group,len(group)//2)
    if np.any(info[:,0]==info[donor,0]):raise ValueError('A block donor must belong to a different episode')
    return choices[donor],donor


@torch.inference_mode()
def full_replay(net,ck,data,choices,base,pol,dec,norm):
    records=[];rng=np.random.default_rng(1818);lang=ck['language']
    for i in range(0,len(data),12):
        es=data[i:i+12];z,q,a,h=observed(base,es);r=context(net,es,lang);m=context(net,es,lang,mask=True);score=net.scores(r,ck['mode']);score_mask=net.scores(m,ck['mode']);normal=hard_cuts(score,net,ck['mode'],ck['threshold'],'learned',ck['cal']['best_constant']);mask=hard_cuts(score_mask,net,ck['mode'],ck['threshold'],'learned',ck['cal']['best_constant']);placebo=normal.copy();fixed=hard_cuts(score,net,ck['mode'],ck['threshold'],'fixed10',10);reference=hard_cuts(score,net,ck['mode'],ck['threshold'],'best_constant',ck['cal']['best_constant']);rr=[]
        for j,e in enumerate(es):
            n=len(e['a']);K=n//BLOCK
            for k in range(K):
                t=k*BLOCK;bound=np.flatnonzero(normal[j,t:t+BLOCK]);assert len(bound)==2 and bound[0]==0 and bound[1]==choices[(e['id'],t)][0];placebo[j,t+1:t+BLOCK]=False;placebo[j,t+choices[(e['id'],t)][1]]=True
            rr.append(dict(episode=e['id'],task=e['task'],frames=n,arms={},masked_disagree=int(np.count_nonzero(mask[j,:n]!=normal[j,:n])),complete_blocks=K))
        for name,cuts in [('learned',normal),('mask',mask),('transplant',placebo),('fixed',fixed),('best_constant',reference)]:
            cost,_=segment_costs(base,pol,dec,es,[0]*len(es),z,h,a,cuts,1,norm,rng,False)
            for j,row in enumerate(rr):
                n=row['frames'];idx=np.flatnonzero(cuts[j,:n]);row['arms'][name]=dict(mae=float(cost[j,:n].mean()),calls=len(idx),starts=idx.tolist());assert (cuts[j,:row['complete_blocks']*BLOCK].reshape(-1,BLOCK).sum(1)==2).all()
        records.extend(rr)
    return records


def report(out):
    metrics={};disagreements={};forecasts={}
    for source in ['metric','pca192']:
        for mode in ['geometry','free']:
            name=source+'_'+mode;seed_rows=[];wins=[];clocks=[]
            for seed in (11,22,33):
                path=out/source/f'{mode}_s{seed}';rows=json.loads(path.with_suffix('.json').read_text());seed_rows.append(rows)
                with np.load(path.with_suffix('.npz')) as f:
                    curve=f['curve'];info=f['info'];r=np.arange(len(curve));clocks.append(f['choice']);vals={k:curve[r,f[s]-FIRST] for k,s in [('learned','choice'),('mask','mask'),('transplant','transplant')]};vals.update(fixed=curve[:,10-FIRST],oracle=curve.min(1),best_constant=curve[:,int(f['best_constant'])-FIRST]);wins.append(vals)
            task=np.array([e['task'] for e in seed_rows[0]]);weights=np.array([e['frames'] for e in seed_rows[0]])
            for arm in seed_rows[0][0]['arms']:
                data=np.mean([[e['arms'][arm]['mae'] for e in group] for group in seed_rows],0);metrics[name+'_sustained_'+arm]=stats(data,task,weights)
            for arm in wins[0]:metrics[name+'_menu_'+arm]=stats(np.mean([v[arm] for v in wins],0),info[:,1])
            disagreements[name]=dict(masked_launch_changes_per100=100*sum(e['masked_disagree'] for group in seed_rows for e in group)/weights.sum()/len(seed_rows),mean_launches_per100=100*sum(e['arms']['learned']['calls'] for group in seed_rows for e in group)/weights.sum()/len(seed_rows));forecasts[name]=np.stack(clocks)
    paired={}
    for mode in ['geometry','free']:
        m='metric_'+mode;p='pca192_'+mode;disagreements[m]['different_second_launch_from_PCA_fraction']=float(np.mean(forecasts[m]!=forecasts[p]));
        for typ in ['menu','sustained']:
            key=m+'_'+typ+'_learned'
            for control in [p+'_'+typ+'_learned',m+'_'+typ+'_fixed',m+'_'+typ+'_mask',m+'_'+typ+'_transplant',m+'_'+typ+'_best_constant']:paired[key+'_minus_'+control]=diff(metrics[key],metrics[control])
    (out/'summary.json').write_text(json.dumps(dict(blocks=len(info),episodes=len(task),frames=int(weights.sum()),metrics=metrics,paired=paired,timing=disagreements),indent=2))


def run(action,study):
    lock=json.loads((study/'freeze.json').read_text());torch.set_float32_matmul_precision('highest');base,pol,dec,norm=setup(action);meta=json.loads((action/'cache/manifest.json').read_text());data=read_episodes(action/'cache',meta['splits']['unseen'],min_length=20);reference_histories(data,base,pol);common_costs(data,base,pol,dec,norm);out=study/'results';out.mkdir(exist_ok=True)
    for source in ['metric','pca192']:
        folder=out/source;folder.mkdir(exist_ok=True);pp=study/'projections'/f'{source}.pt';assert checksum(pp)==lock['projection'][source];add_visual(data,RawProjection(pp))
        for mode in ['geometry','free']:
            for seed in [11,22,33]:
                name=f'{mode}_s{seed}';ckpath=study/'models'/source/f'{name}.pt';assert checksum(ckpath)==lock['models'][source+'/'+ckpath.name];ck=torch.load(ckpath,weights_only=True,map_location='cuda');net=BoundaryRouter().cuda().eval();net.load_state_dict(ck['net']);prefix=folder/name
                if not prefix.with_suffix('.json').exists():
                    lg,curve,info=block_scores(net,mode,data,ck['language']);masked,_,mi=block_scores(net,mode,data,ck['language'],mask=True);assert np.array_equal(info,mi);cut=choose(lg,ck['threshold']).numpy();cut_m=choose(masked,ck['threshold']).numpy();placebo,donor=transplant(info,cut);np.savez_compressed(prefix.with_suffix('.npz'),logits=lg.numpy(),curve=curve.numpy(),info=info,choice=cut,mask=cut_m,transplant=placebo,donor_row=donor,best_constant=ck['cal']['best_constant']);clock={(int(e),int(s)):(int(c),int(d)) for (e,t,s),c,d in zip(info,cut,placebo)};rows=full_replay(net,ck,data,clock,base,pol,dec,norm);tmp=prefix.with_suffix('.part');tmp.write_text(json.dumps(rows));tmp.replace(prefix.with_suffix('.json'))
                print('replayed',source,name,flush=True)
    report(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',type=Path);p.add_argument('study',type=Path);a=p.parse_args();run(a.action,a.study)
