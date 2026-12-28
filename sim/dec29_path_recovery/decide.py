"""Score signed decisions with no native test rewards available to this process."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from model import Gate,STAGES
from fund import funded,threshold,fixed
from protocol import sha,write
from train import load,score_model
from diagnostics import frozen_intervention,trace,dimensionality

def historical(ck,x):
    from legacy_gate import Gate as Prior
    net=Prior('signed');net.load_state_dict(ck['state']);net.eval()
    with torch.inference_mode():
        x=torch.from_numpy(x.astype('float32'));x=torch.cat([x,torch.zeros(*x.shape[:2],1)],-1)
        x=(x-ck['mean'])/ck['std'];return np.stack([net(x[:,t-30:t+1:2])[:,-1].numpy() for t in STAGES],axis=1)

def decide(root):
    torch.set_num_threads(2);lock=json.loads((root/'fit_lock.json').read_text())
    sys.path.insert(0,str(root/'historical_2d'));fresh=load(root,'fresh');old=load(root,'historical');cal=load(root,'calibration')
    batches={'historical':old}
    for tag in ['source_scene','new_task']:
        mask=np.char.startswith(fresh['ids'],tag+'_')
        batches[tag]={k:v[mask] for k,v in fresh.items()};assert mask.sum()==96
    result={};cs={};quality={};traces={};ranks={};train=torch.from_numpy(load(root,'train')['x'].astype('float32'))
    for label,expected in lock['models'].items():
        path=root/'models'/(label+'.pt');assert expected==sha(path)
        ck=torch.load(path,map_location='cpu',weights_only=True);model=Gate(ck['kind']);model.load_state_dict(ck['state']);model.eval()
        data=json.loads((root/'models'/(label+'.json')).read_text());cs[label]=np.array(data['cal_scores'])
        result[label]={tag:score_model(model,torch.from_numpy(d['x'].astype('float32')),ck['mu'],ck['sd']) for tag,d in batches.items()}
        ranks[label]={tag:dimensionality(model,torch.from_numpy(d['x'].astype('float32')),ck['mu'],ck['sd']) for tag,d in batches.items()}
        if label.startswith('full_') and label.endswith('_11'):
            traces[label]=trace(model,train,batches,ck['mu'],ck['sd'])
        if ck['kind'].startswith('forecast') or ck['kind']=='full_tangent':
            stem,se=label.rsplit('_',1);suffix='carry' if ck['kind'].startswith('forecast') else 'unit';control=stem+'_'+suffix+'_'+se
            cs[control],_=frozen_intervention(model,torch.from_numpy(cal['x'].astype('float32')),ck['mu'],ck['sd'])
            result[control]={};quality[label]={}
            for tag,d in batches.items():
                result[control][tag],quality[label][tag]=frozen_intervention(model,torch.from_numpy(d['x'].astype('float32')),ck['mu'],ck['sd'])
    write(root/'trace.json',traces);write(root/'forecast_quality.json',quality);write(root/'dimensionality.json',ranks)
    for seed in (11,22,33):
        key=f'legacy2_{seed}';ck=torch.load(root/'historical_2d'/f'inertia_signed_{seed}.pt',map_location='cpu',weights_only=True)
        cs[key]=historical(ck,cal['x']);result[key]={tag:historical(ck,d['x']) for tag,d in batches.items()}
    for group in sorted({k.rsplit('_',1)[0] for k in list(result)}):
        names=[group+'_'+str(n) for n in (11,22,33)];new=group+'_ensemble'
        cs[new]=np.mean([cs[k] for k in names],axis=0);result[new]={tag:np.mean([result[k][tag] for k in names],axis=0) for tag in batches}
    rows=[];thresholds={};audit=0
    for label,sets in result.items():
        th=threshold(cs[label]);thresholds[label]=th
        for tag,score in sets.items():
            ids=batches[tag]['ids'];choice,guard=funded(ids,score,th)
            # An action at an earlier opportunity may not depend on unused later camera scores.
            for i,j in enumerate(choice):
                if 0<j<4:
                    other=score.copy();other[i,j:]=np.linspace(-100,100,4-j)
                    assert np.array_equal(funded(ids,other,th)[0],choice);audit+=1
            for i,key in enumerate(ids):
                rows.append(dict(cohort=tag,id=str(key),model=label,scores=score[i].tolist(),choice=int(choice[i]),fund_guard=int(guard[i])))
    for tag,d in batches.items():
        for key,sel in zip(d['ids'],fixed(d['ids'])):rows.append(dict(cohort=tag,id=str(key),model='alternating_fixed5',scores=None,choice=int(sel),fund_guard=0))
    with (root/'choices.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    write(root/'choice_lock.json',dict(choices=sha(root/'choices.jsonl'),training=sha(root/'fit_lock.json'),test_inputs={k:sha(root/(k+'.npz')) for k in ('historical','fresh')},calibration=sha(root/'calibration.npz'),
        rank=sha(root/'dimensionality.json'),trace=sha(root/'trace.json'),forecast=sha(root/'forecast_quality.json'),diagnostics_source=sha(Path(__file__).with_name('diagnostics.py')),thresholds=thresholds,models=list(result),opportunity_count=4,counterfactual_score_checks=audit,score_program=sha(Path(__file__)),funder=sha(Path(__file__).with_name('fund.py')),
        first_option=0,selection_index_to_native_tick=[0,1,3,5,8],fresh_outcome_files_on_training_host=False))
    print('sealed',len(rows),'decisions',audit,'unseen-suffix tests',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);decide(p.parse_args().root)

