"""Open held-out episode histories only after all source-dependent model choices have been frozen."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from core import Dataset,Policy,SEEDS,ALPHA,sha,write
from fit import evaluate
from metrics import records,aggregate,detect

def paper_rows(pred,threshold,root,key):
    out=records(pred,threshold);dest=root/'predictions';dest.mkdir(exist_ok=True)
    lens=[len(p['event']) for p in pred]
    fields={k:np.concatenate([p[k] for p in pred]).astype('float16') for k in ('switch','arm','grip','gain')}
    np.savez_compressed(dest/(key+'.npz'),ids=[p['id'] for p in pred],length=lens,**fields)
    return out

def pixel_cases(root,ds):
    p=root/'pixel_pairs';lock=json.loads((p/'lock.json').read_text());assert lock['windows']==180
    out=[]
    for t in range(10):
        with np.load(p/f'task_{t}.npz') as f:ix=f['index'];mats={k:f[k] for k in ('clean','jitter')}
        for j,(_,_,uid,start) in enumerate(ix):
            entry=ds.rows[int(uid)];assert entry['task']==t
            head=int(start)-4;off=entry['off'];case=dict(uid=int(uid),start=int(start),head=head,off=off,task=t)
            for group,mat in mats.items():
                raw=mat[j].astype('float32');items={'raw':raw.astype('float16')}
                for mode,alpha in ALPHA.items():
                    last=ds.arr[mode][off+head-1].cpu().numpy().astype('float32') if head else raw[0].copy()
                    vals=[]
                    for frame in raw:
                        last=last+alpha*(frame-last);vals.append(last)
                    items[mode]=np.stack(vals).astype('float16')
                case[group]={k:torch.tensor(v,device='cuda').float() for k,v in items.items()}
            out.append(case)
    return out

@torch.inference_mode()
def optical(net,ds,mode,condition,cases,threshold):
    result=[]
    for case in cases:
        off,start,head,t=case['off'],case['start'],case['head'],case['task']
        end=start+24;idx=torch.arange(off,off+end,device='cuda')[None];ts=torch.tensor([t],device='cuda')
        a,b,q,l=ds.input(idx,ts,mode)
        if mode!='state':
            base=mode if mode in ALPHA else 'raw' if mode=='raw' else 'slow4'
            changed=case[condition];s=ds.stats;current=(changed[base]-s['v_mean'])/s['v_sd']
            a=a.clone();b=b.clone();a[0,head:]=current
            if mode=='innovation':b[0,head:]=(changed['raw']-changed['slow4'])/s['v_sd']
            elif mode=='dual':b[0,head:]=(changed['raw']-s['v_mean'])/s['v_sd']
            else:b[0,head:]=current
        pred,grip,logits,gain,_=net(a,b,q,l);target=ds.arr['a'][idx][0,start:]
        ev=ds.arr['evt'][idx][0,start:].cpu().numpy()
        prob=logits[0].softmax(-1).cpu().numpy()
        pts=[(j-start,d) for j,d in detect(prob,threshold) if j>=start]
        gt={int(k):int(ev[k]) for k in np.flatnonzero(ev)};matched=[]
        for point,d in pts:
            candidates=[i for i in range(point-2,point+3) if gt.get(i)==d]
            if candidates:
                near=min(candidates,key=lambda i:(abs(point-i),i));matched.append(point-near);del gt[near]
        scaled=(target[:,:6]-ds.stats['a_mean'][:6])/ds.stats['a_sd'][:6];err=(pred[0,start:]-scaled).abs();g=gain[0,start:].cpu().numpy()
        result.append(dict(id=case['uid'],start=start,task=t,n=24,events=int(np.sum(ev>0)),pred=len(pts),tp=len(matched),match_abs_error=sum(abs(v) for v in matched),match_signed_error=sum(matched),scaled_arm_error=float(err.mean()),native_arm_error=float((err*ds.stats['a_sd'][:6]).mean()),
                           gripper_accuracy=float(((grip[0,start:]>=0)==(target[:,6]>=0)).float().mean()),gain_at_event=float(g[ev>0].mean()) if np.any(ev>0) else None,gain_else=float(g[ev==0].mean()),
                           detections=pts,observed=[[int(k),int(ev[k])] for k in np.flatnonzero(ev>0)]))
    return result

@torch.inference_mode()
def invert(ds,net):
    # This control uses a causal reconstruction from the stored, half-rounded EMA history.
    # Temporarily give the raw policy only those reconstructed values and restore ownership afterward.
    original=ds.arr['raw'];x=torch.empty_like(original);s=ds.arr['slow4']
    for entry in ds.rows.values():
        off=entry['off'];end=off+entry['n'];x[off]=s[off]
        x[off+1:end]=4*s[off+1:end].float()-3*s[off:end-1].float()
    ds.arr['raw']=x
    try:return evaluate(net,ds,'raw','unseen','clean')
    finally:ds.arr['raw']=original

def run(root,part):
    while not (root/'fit_lock.json').is_file():time.sleep(5)
    if part=='pixel':
        while not (root/'pixel_pairs/lock.json').is_file():time.sleep(5)
    lock=json.loads((root/'fit_lock.json').read_text());ds=Dataset(root);torch.set_num_threads(1)
    cases=pixel_cases(root,ds) if part=='pixel' else None
    out=root/('test_'+part);out.mkdir(exist_ok=True)
    for name,weight in lock['checkpoints'].items():
        dest=out/(name+'.json')
        if dest.exists():continue
        res={};mode=name.split('_')[1];net=Policy(name.startswith('proprio_')).cuda().eval();p=root/'models'/(name+'.pt')
        assert sha(p)==weight;net.load_state_dict(torch.load(p,map_location='cuda',weights_only=True));th=lock['configuration'][name]['threshold']
        conditions=['clean','lag2']+(['mask','old_innovation'] if mode=='innovation' else [])+(['invert'] if mode=='raw' else []) if part=='main' else ['clean','jitter']
        for condition in conditions:
            if part=='pixel':metrics=optical(net,ds,mode,condition,cases,th)
            else:
                pred=invert(ds,net) if condition=='invert' else evaluate(net,ds,mode,'unseen',condition)
                metrics=paper_rows(pred,th,root,name+'_'+condition)
            res[condition]=dict(**aggregate(metrics),by_episode=metrics)
        write(dest,res);print(part,name,flush=True)
    write(root/(part+'_lock.json'),dict(fit=sha(root/'fit_lock.json'),result={p.stem:sha(p) for p in sorted(out.glob('*.json'))},source=sha(Path(__file__))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('part',choices=['main','pixel']);a=p.parse_args();run(a.root,a.part)
