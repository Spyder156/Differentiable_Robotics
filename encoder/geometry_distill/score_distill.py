"""Measure held-out stopping-function agreement above decision baserates and action preservation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from fit_distill import SmallRouter,teacher,prep
from fit_router import context,block_scores
from dense_model import BLOCK,FIRST,LAST,choose
from dense_evaluate import hard_cuts
from dense_train import checksum,setup
from cost_curve import observed
from train import segment_costs


def decision_stats(y,p,curve,probs):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int);n=len(y);T=LAST-FIRST+1;Y=np.bincount(y-FIRST,minlength=T)/n;P=np.bincount(p-FIRST,minlength=T)/n;chance=float(Y@P);match=(y==p);e=abs(y-p);r=np.arange(n);cost=curve[r,p-FIRST];tcost=curve[r,y-FIRST];non=y<LAST;per=[match[y==t].mean() for t in range(FIRST,LAST+1) if np.any(y==t)];conf=np.zeros((T,T),int);np.add.at(conf,(y-FIRST,p-FIRST),1)
    return dict(n=n,exact=float(match.mean()),chance=chance,kappa=float((match.mean()-chance)/max(1e-8,1-chance)),above_chance=float(match.mean()-chance),source_marginal_expected=float(Y@probs),within_one=float((e<=1).mean()),mean_abs_ticks=float(e.mean()),teacher_forced15=float((~non).mean()),predeadline_exact=float(match[non].mean()) if non.any() else 0,predeadline_n=int(non.sum()),macro_phase_recall=float(np.mean(per)),cost=float(cost.mean()),teacher_cost=float(tcost.mean()),absolute_cost_change=float(abs(cost-tcost).mean()),cost_minus_teacher=float((cost-tcost).mean()),more_than_01_worse=float((cost>tcost+.01).mean()),confusion=conf.tolist())


@torch.inference_mode()
def replay(net,mode,threshold,data,lang,base,pol,dec,norm,constant=None):
    rng=np.random.default_rng(8831);result=[]
    for i in range(0,len(data),12):
        es=data[i:i+12];z,q,a,h=observed(base,es)
        if constant is None:s=net.scores(context(net,es,lang),mode);cuts=hard_cuts(s,net,mode,threshold,'learned',10)
        else:
            n,T=q.shape[:2];cuts=np.zeros((n,T),bool);cuts[:,::BLOCK]=True;cuts[:,constant::BLOCK]=True
        cost,_=segment_costs(base,pol,dec,es,[0]*len(es),z,h,a,cuts,1,norm,rng,False)
        for j,e in enumerate(es):
            n=len(e['a']);result.append(dict(episode=e['id'],task=e['task'],frames=n,mae=float(cost[j,:n].mean()),calls=int(cuts[j,:n].sum())))
    return result


def cluster(delta):
    rng=np.random.default_rng(11076);bs=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);return dict(task_macro=float(delta.mean()),cluster95=np.percentile(bs,[2.5,97.5]).tolist())


def aggregate(out,records):
    table={};tasks={};ids=None
    metrics=['exact','chance','kappa','above_chance','source_marginal_expected','within_one','mean_abs_ticks','teacher_forced15','predeadline_exact','predeadline_n','macro_phase_recall','cost','teacher_cost','absolute_cost_change','cost_minus_teacher','more_than_01_worse','sustained','teacher_sustained']
    for mode in ('geometry','free'):
        for arm in ['cross','same','other_original','matched_small_action','same_small_action','source_majority','fixed10','teacher']:
            key=mode+'_'+arm;seeds=[r[key] for r in records];ids=sorted(seeds[0]['tasks']);tasks[key]={m:np.mean([[v['tasks'][t][m] for t in ids] for v in seeds],0) for m in metrics};table[key]={m:float(np.mean([v['micro'][m] for v in seeds])) for m in metrics};table[key]['n']=seeds[0]['micro']['n'];table[key]['per_seed_exact']=[v['micro']['exact'] for v in seeds];table[key]['per_seed_kappa']=[v['micro']['kappa'] for v in seeds]
    comparisons={}
    for mode in ('geometry','free'):
        cross=tasks[mode+'_cross'];comparisons[mode+'_cross_above_marginal_chance']=cluster(cross['above_chance']);comparisons[mode+'_cross_sustained_minus_teacher']=cluster(cross['sustained']-cross['teacher_sustained']);comparisons[mode+'_cross_cost_minus_teacher']=cluster(cross['cost_minus_teacher']);
        for arm in ['same','source_majority','other_original','matched_small_action']:
            ref=tasks[mode+'_'+arm];comparisons[mode+'_cross_minus_'+arm]={m:cluster(cross[m]-ref[m]) for m in ['exact','kappa','within_one','mean_abs_ticks','absolute_cost_change','sustained']}
    (out/'summary.json').write_text(json.dumps(dict(report='Teacher is the first part of each row name. Cross uses the OTHER output rule; same uses the SAME rule. Chance is the overlap of independent teacher and student cut-age marginals.',groups=len(ids),table=table,paired=comparisons),indent=2))


def run(action,routers,root):
    freeze=json.loads((root/'freeze.json').read_text());assert checksum(routers/'freeze.json')==freeze['teacher_freeze'] and checksum(root/'source_clocks.json')==freeze['clock'];clocks=json.loads((root/'source_clocks.json').read_text());torch.set_float32_matmul_precision('highest');data=prep(action,routers,'unseen');base,pol,dec,norm=setup(action);out=root/'results';out.mkdir(exist_ok=True);records=[];constant_roll={}
    for seed in [11,22,33]:
        path=out/f'seed{seed}.json'
        if path.exists():records.append(json.loads(path.read_text()));continue
        splits={};streams={};result={}
        for mode in ['geometry','free']:
            net,ck=teacher(routers,mode,seed);lang=ck['language'];lg,curve,info=block_scores(net,mode,data,lang);splits[mode]=choose(lg,ck['threshold']).numpy();streams[mode]=[dict(episode=r['episode'],task=r['task'],frames=r['frames'],mae=r['arms']['learned']['mae']) for r in json.loads((routers/'results/metric'/f'{mode}_s{seed}.json').read_text())]
        for aim in ['action','geometry','free']:
            for mode in ['geometry','free']:
                key=aim+'_to_'+mode;file=root/'models'/f'{key}_s{seed}.pt';assert checksum(file)==freeze['models'][file.name];ck=torch.load(file,weights_only=True,map_location='cuda');net=SmallRouter().cuda().eval();net.load_state_dict(ck['net']);lg,_,ii=block_scores(net,mode,data,lang);assert np.array_equal(ii,info);splits[key]=choose(lg,ck['threshold']).numpy();streams[key]=replay(net,mode,ck['threshold'],data,lang,base,pol,dec,norm)
        for target,other in [('geometry','free'),('free','geometry')]:
            prior=clocks[f'{target}_s{seed}'];source_clock=prior['mode'];tags=dict(cross=target+'_to_'+other,same=target+'_to_'+target,other_original=other,matched_small_action='action_to_'+other,same_small_action='action_to_'+target,source_majority='clock'+str(source_clock),fixed10='clock10',teacher=target)
            for t in [source_clock,10]:
                tag='clock'+str(t);splits[tag]=np.full(len(info),t)
                if t not in constant_roll:constant_roll[t]=replay(None,None,None,data,lang,base,pol,dec,norm,constant=t)
                streams[tag]=constant_roll[t]
            y=splits[target];orig=streams[target];wt=np.array([r['frames'] for r in orig]);ts=np.array([r['task'] for r in orig]);tc=np.array([r['mae'] for r in orig]);probs=np.array(prior['probs']);curve0=curve.numpy()
            for arm,key in tags.items():
                p=splits[key];sc=np.array([r['mae'] for r in streams[key]]);micro=decision_stats(y,p,curve0,probs);micro['sustained']=float(np.average(sc,weights=wt));micro['teacher_sustained']=float(np.average(tc,weights=wt));group={}
                for t in np.unique(info[:,1]):
                    ix=info[:,1]==t;j=ts==t;v=decision_stats(y[ix],p[ix],curve0[ix],probs);v['sustained']=float(np.average(sc[j],weights=wt[j]));v['teacher_sustained']=float(np.average(tc[j],weights=wt[j]));group[str(t)]=v
                result[target+'_'+arm]=dict(micro=micro,tasks=group,student=key,source_clock=source_clock)
        np.savez_compressed(out/f'splits_s{seed}.npz',info=info,curve=curve.numpy(),**splits);path.write_text(json.dumps(result,allow_nan=False));records.append(result);print('scored seed',seed,flush=True)
    aggregate(out,records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',type=Path);p.add_argument('routers',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.action,a.routers,a.root)
