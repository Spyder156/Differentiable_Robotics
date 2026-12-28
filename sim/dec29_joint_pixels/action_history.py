"""Isolate the effect of feeding the robot its own preceding command on a fixed expert sensor trace."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from joint import Windows,Tail,features,save_json
from study import Policy,HISTORY,KINDS,SEEDS,TOTAL,LOW,HIGH
from report import cluster

@torch.no_grad()
def replay(net,b,kind,mode):
    z,q,prev,words,target=b
    vis=(z-net.zm)/net.zs;v=net.visual(vis);state=(q-net.qm)/net.qs;lang=net.lang(words)
    m=None;points=[];out=[];raw=[];cumulative=torch.zeros(len(z),device=z.device)
    cuts=torch.zeros(len(z),dtype=torch.long,device=z.device);rows=torch.arange(len(z),device=z.device)
    for i in range(z.shape[1]):
        t=i-HISTORY;prior=prev[:,i]
        if t>0 and mode!='teacher':
            if mode=='self':prior=issued
            elif mode=='gripper_self':prior=torch.cat([prior[:,:6],issued[:,6:]],1)
            elif mode=='arm_self':prior=torch.cat([issued[:,:6],prior[:,6:]],1)
        h,m=net.memory(torch.cat((v[:,i],state[:,i],prior,lang),1)[:,None],m)
        h=h[:,0];p=vis[:,i]+net.enrich(h);points.append(p)
        if t<0:continue
        if t==0:
            token=net.decode(p).reshape(-1,HIGH,7);at=h;age=torch.zeros_like(rows)
        elif LOW<=t<=HIGH:
            if kind=='fixed':renew=(cuts==0)&(t==12)
            else:
                d1=points[-2]-points[-3];d2=p-points[-2]
                turn=(F.normalize(d2,dim=-1,eps=1e-6)-F.normalize(d1,dim=-1,eps=1e-6)).norm(dim=-1)/2
                turn=torch.where((d1.norm(dim=-1)>1e-6)&(d2.norm(dim=-1)>1e-6),turn,0.)
                rd=net.direct_visual
                direct=net.boundary(torch.cat([rd(p),rd(d1),rd(d2)],1)).squeeze(-1)
                cumulative=cumulative+F.logsigmoid(-net.logit(turn,direct,kind))
                renew=(cuts==0)&((cumulative<=np.log(.5))|(t==HIGH))
            cuts=torch.where(renew,t,cuts)
            token=torch.where(renew[:,None,None],net.decode(p).reshape(-1,HIGH,7),token)
            at=torch.where(renew[:,None],h,at);age=torch.where(renew,0,age)
        held=token[rows,age];pred=held+net.feedback(torch.cat([held,h-at],1))
        issued=(pred*net.ast+net.am).clamp(-1,1)
        issued[:,6]=torch.where(issued[:,6]>=0,1.,-1.)
        raw.append(issued.clone());out.append(pred);age+=1
    predictions=torch.stack(out,1);executed=torch.stack(raw,1)
    y=(target-net.am)/net.ast
    err=(predictions-y).abs()
    truth=target[:,:,6]>=0
    initial=prev[:,HISTORY,6]>=0;model_sign=executed[:,:,6]>=0
    change=truth!=torch.cat([initial[:,None],truth[:,:-1]],1)
    return dict(err=err.mean((1,2)),arm=err[:,:,:6].mean((1,2)),grip=(model_sign!=truth).float().mean(1),
                transition_count=change.sum(1),right_on_transition=((model_sign==truth)&change).sum(1),cut=cuts)

@torch.inference_mode()
def run(root,strict=False):
    torch.backends.cudnn.allow_tf32=not strict
    ds=Windows(root);ids=ds.test;labels=ds.index[ids,1];results={}
    for phase in ('frozen','joint'):
        for k in KINDS:
            aggregate={}
            for seed in SEEDS:
                name=f'{phase}_{k}_{seed}';f=root/'models'/name
                ck=torch.load(f.with_suffix('.pt'),map_location='cuda',weights_only=True)
                src=json.loads(f.with_suffix('.json').read_text())['test']
                st=ck['motor'];net=Policy({z:st[z] for z in ('zm','zs','qm','qs','am','ast')},ds.words.shape[1]).cuda().eval()
                net.load_state_dict(st);tail=None
                if phase=='joint':tail=Tail(features(root));tail.load_state_dict(ck['camera'])
                per={}
                for pos in range(0,len(ids),4):
                    b=ds.batch(ids[pos:pos+4],tail)
                    for mode in ('teacher','arm_self','gripper_self','self'):
                        y=replay(net,b,k,mode)
                        for key,a in y.items():per.setdefault((mode,key),[]).append(a.cpu().numpy())
                per={k:np.concatenate(v) for k,v in per.items()}
                refcuts=np.asarray(src['cut']);same=(per['teacher','cut']==refcuts)
                difference=np.abs(per['teacher','err']-src['error'])
                parity=dict(windows=len(same),same_cut=int(same.sum()),max_error_same_cut=float(difference[same].max()),moved=np.flatnonzero(~same).tolist(),all_max=float(difference.max()))
                print(name,'nominal parity',parity,flush=True)
                if same.mean()<.98 or difference[same].max()>.003:raise ValueError(('Nominal reference mismatch',name,parity))
                results[name+'_nominal_parity']=parity
                for key,v in per.items():aggregate.setdefault(key,[]).append(v)
            panels={}
            for mode in ('teacher','arm_self','gripper_self','self'):
                def metric(key):return np.mean(aggregate[mode,key],0)
                total=metric('transition_count').sum()
                panels[mode]=dict(error=cluster(metric('err'),labels),arm=cluster(metric('arm'),labels),
                    grip_mismatch=cluster(metric('grip'),labels),correct_at_transition=float(metric('right_on_transition').sum()/max(total,1)),
                    transitions=int(total),delta=cluster(metric('err')-np.mean(aggregate['teacher','err'],0),labels))
            results[phase+'_'+k]=panels
    save_json(root/('action_history_strict.json' if strict else 'action_history.json'),dict(strict=strict,results=results,windows=len(ids),instructions=len(np.unique(labels)),description='Identical held-out expert images, physical states and initial command history. Only the previous-command channel is intervened on; this is not a physical rollout.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--strict',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.root,a.strict)
