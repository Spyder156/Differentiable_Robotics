"""Fit all source policies and lock source-selected checkpoints and event thresholds."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from core import Dataset,Policy,MODES,SEEDS,THRESHOLDS,losses,sha,write
from metrics import records,aggregate

@torch.inference_mode()
def evaluate(net,ds,mode,part='validation',condition='clean'):
    result=[];rows=sorted(ds.splits[part],key=lambda r:ds.rows[r['id']]['n'])
    for start in range(0,len(rows),12):
        subset=rows[start:start+12];ix,off,tasks,ns=ds.indices(subset)
        a,b,q,lang=ds.input(ix,tasks,mode,lag=2 if condition=='lag2' else 0,offset=off)
        if condition=='mask':b=torch.zeros_like(b)
        if condition=='old_innovation':
            _,b,_,_=ds.input(ix,tasks,mode,lag=2,offset=off)
        pred,grip,logits,gain,_=net(a,b,q,lang)
        target=ds.arr['a'][ix];arm=pred*ds.stats['a_sd'][:6]+ds.stats['a_mean'][:6]
        ab=(arm-target[...,:6]).abs();ae=ab.mean(-1);ne=(ab/ds.stats['a_sd'][:6]).mean(-1)
        gp=((grip>=0)==(target[...,6]>=0));event=ds.arr['evt'][ix]
        vals=[t.cpu().numpy() for t in (logits.softmax(-1),event,ae,ne,gp,gain,pred,grip.sigmoid())]
        for j,(r,n) in enumerate(zip(subset,ns)):
            result.append(dict(id=r['id'],task=r['task'],**{k:a[j,:n] for a,k in zip(vals,['switch','event','arm_error','scaled_error','sign_correct','gain','arm','grip'])}))
    return result

def calibrate(pred):
    top=None
    for th in THRESHOLDS:
        score=aggregate(records(pred,th))
        f=score['macro']['f1'];criterion=score['macro']['arm_error']+1-f
        if top is None or criterion<top[0]:top=(criterion,th,score)
    return top

def train(root,ds):
    torch.set_num_threads(1);start=time.monotonic();(root/'models').mkdir(exist_ok=True)
    for seed in SEEDS:
        for modal in ('vision','proprio'):
            for mode in (*MODES,*(['state'] if modal=='proprio' else [])):
                name=f'{modal}_{mode}_{seed}';base=root/'models'/name
                if base.with_suffix('.json').exists():continue
                torch.manual_seed(seed);rng=np.random.default_rng(seed)
                net=Policy(modal=='proprio').cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
                trace=[];best=float('inf')
                for t in range(1,601):
                    ix,task=ds.batch(rng);loss=losses(net,ds,ix,task,mode);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    if t in (200,400,600):
                        net.eval();crit,threshold,score=calibrate(evaluate(net,ds,mode));net.train()
                        trace.append(dict(step=t,criterion=crit,threshold=threshold,validation=score['macro']))
                        if crit<best:
                            best=crit;select=t;chosen=threshold;valid=score
                            tmp=base.with_suffix('.tmp');torch.save(net.state_dict(),tmp);tmp.replace(base.with_suffix('.pt'))
                write(base.with_suffix('.json'),dict(seed=seed,mode=mode,modal=modal,selected_step=select,criterion=best,threshold=chosen,validation=valid,trace=trace,weight=sha(base.with_suffix('.pt')),params=sum(p.numel() for p in net.parameters())))
                print(name,select,round(best,3),round(time.monotonic()-start),flush=True)
    metadata={p.stem:json.loads(p.read_text()) for p in sorted((root/'models').glob('*.json'))};assert len(metadata)==39
    best={f'{mo}_{s}':min((f'{mo}_slow{k}_{s}' for k in (8,4,2)),key=lambda n:metadata[n]['criterion']) for mo in ('vision','proprio') for s in SEEDS}
    write(root/'fit_lock.json',dict(checkpoints={n:d['weight'] for n,d in metadata.items()},configuration={n:{k:d[k] for k in ('selected_step','threshold','criterion','params')} for n,d in metadata.items()},best_slow=best,source_counts={p:len(a) for p,a in ds.splits.items()},
         source_frames=sum(ds.rows[r['id']]['n'] for r in ds.splits['train']),source_events=sum(len(ds.rows[r['id']]['events']) for r in ds.splits['train']),design=sha(root/'data/design.json'),protocol=sha(root/'code/PROTOCOL.md'),sources={p:sha(root/'code'/p) for p in ('core.py','fit.py','metrics.py')}))
    print('fit lock sealed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();train(a.root,Dataset(a.root))
