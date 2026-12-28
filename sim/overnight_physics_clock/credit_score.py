"""Independent paired new-task return accounting, including ties and unavailable hindsight oracle."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,spearmanr
import torch
from dataset import read_ref,forks,partition
from mixer import Mixer,MODES

@torch.no_grad()
def predict(net,x):
    score=[];turn=[]
    for start in range(0,len(x[0]),12):
        s,b,*_=net(*(v[start:start+12] for v in x))
        score.extend(s.numpy());turn.extend(b.numpy())
    return np.asarray(score),np.asarray(turn)
def pack(rows):return [torch.as_tensor(np.stack(z),dtype=torch.float32) for z in zip(*[r['inputs'] for r in rows])]
def summarize(choice,margin,dy,term,groups):
    margin=np.asarray(margin,dtype=float)
    good=term!=0;pos=term==1;neg=term==-1
    bins=np.asarray(margin)[good];rank=rankdata(bins)
    au=(rank[pos[good]].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum()) if pos.any() and neg.any() else None
    benefit=choice*dy;regret=np.maximum(0,dy)-benefit
    unique=sorted(set(groups));cluster=np.array([benefit[groups==k].mean() for k in unique])
    rng=np.random.default_rng(39);ci=np.quantile(rng.choice(cluster,(5000,len(cluster))).mean(1),[.025,.975])
    corr=spearmanr(margin,dy).statistic if np.ptp(margin)>0 and np.ptp(dy)>0 else None
    return dict(pairs=len(dy),task_groups=len(unique),early_fraction=float(choice.mean()),mean_regret=float(regret.mean()),
        utility_gain_over_late=float(benefit.mean()),gain_task_interval=ci.tolist(),
        terminal_advantage_over_late=float((choice*term).sum()),terminal_changes=int(good.sum()),
        oracle_terminal_choices=float(np.where(pos,choice,1-choice)[good].sum()),
        terminal_direction_auc=None if au is None else float(au),score_return_spearman=None if corr is None else float(corr))
def main(root):
    torch.set_num_threads(3);out=root/'credit_test';spec=json.loads((root/'credit_protocol.json').read_text());s=dict(np.load(root/'models/statistics.npz'))
    cases=spec['cases'];refs={c['id']:read_ref(out/'reference'/(c['id']+'.npz')) for c in cases}
    rows=forks(out,refs,cases,s);case_group={c['id']:c['suite']+'/'+str(c['task']) for c in cases}
    groups=np.array([case_group[r['case']] for r in rows])
    dy=np.array([r['diff'] for r in rows]);term=np.array([r['terminal'] for r in rows]);x=pack(rows)
    decisions={};margins={}
    for name in MODES:
        selected=[];angles=[]
        for seed in (11,22,33):
            ck=torch.load(root/'models'/f'{name}_s{seed}.pt',map_location='cpu',weights_only=True)
            model=Mixer(name).eval();model.load_state_dict(ck['state'])
            score,bend=predict(model,x);selected.append(score-ck['threshold']);angles.append(bend)
        m=np.mean(selected,axis=0);decisions[name]=m>0;margins[name]=m
    # A source-pretrained geometry alone, with threshold chosen before any evaluation from training scores.
    train=partition(root)['train'];train_refs={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for c in train}
    source_x=pack(forks(root,train_refs,train,s));signals=[]
    for seed in (11,22,33):
        m=Mixer('prefix_turn').eval()
        m.load_state_dict(torch.load(root/'models'/f'init_prefix_turn_s{seed}.pt',map_location='cpu',weights_only=True))
        threshold=np.median(predict(m,source_x)[0]);signals.append(predict(m,x)[0]-threshold)
    margins['pretrained_turn']=np.mean(signals,axis=0);decisions['pretrained_turn']=margins['pretrained_turn']>0
    for key,choice in [('always_early',np.ones(len(rows))),('always_late',np.zeros(len(rows))),('fair_coin_expectation',np.full(len(rows),.5)),('oracle',(dy>0))]:
        decisions[key]=choice;margins[key]=choice
    stats={k:summarize(np.asarray(c,float),margins[k],dy,term,groups) for k,c in decisions.items()}
    diffs={};rng=np.random.default_rng(100)
    for k in ('prefix_direct','prefix_stopgrad','prefix_shuffle','pretrained_turn','fair_coin_expectation'):
        change=(decisions['prefix_turn'].astype(float)-np.asarray(decisions[k],float))*dy
        cluster=np.asarray([change[groups==g].mean() for g in np.unique(groups)])
        diffs[k]=dict(task_mean=float(cluster.mean()),interval=np.quantile(rng.choice(cluster,(5000,len(cluster))).mean(1),[.025,.975]).tolist())
    report=dict(summary=stats,geometry_minus_comparator=diffs,physical_reference_cases=len(cases),turn_labels=dict(early_terminal_better=int((term==1).sum()),late_terminal_better=int((term==-1).sum()),ties=int((term==0).sum())),
        pairs=[dict(case=r['case'],tick=r['t'],return_delta=r['diff'],terminal_delta=r['terminal'],margin={k:float(m[i]) for k,m in margins.items()}) for i,r in enumerate(rows)])
    p=root/'heldout_credit.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(p)
    print(report['turn_labels'],diffs,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
