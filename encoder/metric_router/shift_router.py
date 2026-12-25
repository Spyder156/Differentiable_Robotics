"""Hold the action camera fixed and perturb only the boundary camera at its true decision tick."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from evaluate_router import checksum
from dense_model import BLOCK,FIRST,LAST,choose
from fit_router import add_visual
from metric_router import BoundaryRouter,RawProjection
from train import read_episodes


def summary(records):
    out={};by={}
    for key,rows in records.items():
        name=key.rsplit('_s',1)[0]
        for size in [1,2]:
            parts=[r for r in rows if r['size']==size];groups=sorted(set(r['task'] for r in parts));tag=f'{name}_{size}px';by.setdefault(tag,[]);arr=np.array([[np.mean([r[k] for r in parts if r['task']==g]) for k in ['abs_logit','split_changed','abs_shift_ticks','imitation_delta']] for g in groups]);by[tag].append(arr);out.setdefault(tag,[]).append(dict(n=len(parts),pending=sum(r['pending'] for r in parts),abs_logit=float(np.mean([r['abs_logit'] for r in parts])),changed_rate=float(np.mean([r['split_changed'] for r in parts])),abs_shift_ticks=float(np.mean([r['abs_shift_ticks'] for r in parts])),mean_imitation_delta=float(np.mean([r['imitation_delta'] for r in parts]))))
    tables={tag:{k:float(np.mean([s[k] for s in seeds])) for k in seeds[0]} for tag,seeds in out.items()};paired={}
    for mode in ['geometry','free']:
        for size in [1,2]:
            suffix=f'{mode}_{size}px';x=np.mean(by['metric_'+suffix],axis=0)-np.mean(by['pca192_'+suffix],axis=0);rng=np.random.default_rng(2161);bs=x[rng.integers(len(x),size=(10000,len(x)))].mean(1);paired[suffix]=dict(order=['abs_logit_change','changed_launch_probability','abs_shift_ticks','imitation_delta'],task_delta=x.mean(0).tolist(),paired_cluster95=np.percentile(bs,[2.5,97.5],axis=0).T.tolist())
    return dict(table=tables,metric_minus_pca=paired)


@torch.inference_mode()
def run(action,previous,root):
    lock=json.loads((root/'freeze.json').read_text());out=root/'jitter';out.mkdir(exist_ok=True);plan=dict(eligibility='A genuine original paired translation whose observation falls at phase 5 through 14 in a complete twenty-tick block. Include all such held-out pairs regardless of the policy decision.',intervention='Compare two otherwise identical full causal visual histories. At the selected tick replace the router-only visual input with the separately encoded clean frame or its shifted counterpart. The motor and physical observation streams remain fixed.',metrics=['absolute logit change at affected step','whether or not the selected second launch changes, its absolute displacement, extra normalized motor MAE using canonical exact 11-split curves'],seeds=[11,22,33]);(out/'plan.json').write_text(json.dumps(plan,indent=2));meta=json.loads((action/'cache/manifest.json').read_text());rows=read_episodes(action/'cache',meta['splits']['unseen'],min_length=BLOCK);torch.set_float32_matmul_precision('highest');results={}
    with np.load(root/'results'/'metric/geometry_s11.npz') as f:costs={(int(e),int(t)):v for (e,task,t),v in zip(f['info'],f['curve'])}
    for source in ['metric','pca192']:
        pj=RawProjection(root/'projections'/f'{source}.pt');add_visual(rows,pj)
        for e in rows:
            with np.load(previous/'jitter/unseen'/e['file']) as d:
                stamps=d['t'];valid=(stamps%BLOCK>=FIRST)&(stamps%BLOCK<LAST)&((stamps//BLOCK+1)*BLOCK<=len(e['a']));t=stamps[valid];e['event_times']=t;e['sizes']=np.max(abs(d['xy'][valid]),axis=1);e['variants']=[pj(torch.from_numpy(d[k][valid])).cuda() for k in ['clean','translated']]
        for mode in ['geometry','free']:
            for seed in [11,22,33]:
                key=f'{source}_{mode}_s{seed}';path=root/'models'/source/f'{mode}_s{seed}.pt';assert checksum(path)==lock['models'][source+'/'+path.name];ck=torch.load(path,weights_only=True,map_location='cuda');net=BoundaryRouter().cuda().eval();net.load_state_dict(ck['net']);records=[]
                for e in rows:
                    ts=e['event_times'];n=len(ts)
                    if not n:continue
                    idx=torch.tensor(ts,device='cuda').repeat(2);ii=torch.arange(2*n,device='cuda');frames=e['visual'][None].expand(2*n,-1,-1).clone();frames[ii,idx]=torch.cat(e['variants']);q=e['q'][None].expand(2*n,-1,-1);prev=F.pad(e['a'][:-1],(0,0,1,0))[None].expand(2*n,-1,-1);goal=ck['language'][e['task']:e['task']+1].expand(2*n,-1);h,_=net.trajectory(frames,goal,q,prev);s=net.scores(h,mode);phase=idx%BLOCK;start=idx-phase;window=s[ii[:,None],start[:,None]+torch.arange(BLOCK,device='cuda')];v=net.hazards(window);cut=choose(v,ck['threshold']).cpu().numpy();value=v[ii,phase-FIRST].cpu().numpy()
                    for j,t in enumerate(ts):
                        a=int(cut[j]);b=int(cut[j+n]);curve=costs[(e['id'],int(t-t%BLOCK))];records.append(dict(episode=e['id'],task=e['task'],frame=int(t),size=int(e['sizes'][j]),pending=bool(a>=t%BLOCK),clean_launch=a,perturbed_launch=b,abs_logit=float(abs(value[j]-value[j+n])),split_changed=int(a!=b),abs_shift_ticks=abs(a-b),imitation_delta=float(curve[b-FIRST]-curve[a-FIRST])))
                (out/f'{key}.json').write_text(json.dumps(records,allow_nan=False));results[key]=records
    (out/'summary.json').write_text(json.dumps(summary(results),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',type=Path);p.add_argument('previous',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.action,a.previous,a.root)
