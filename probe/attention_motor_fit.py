"""Matched source fits and calibrated policy/causality tests for ordered refiner passes."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from attention_motor import Refiner

ROOT=Path(os.environ.get('ATTENTION_MOTOR_ROOT','/workspace/attention_motor'))
EXPLICIT=os.environ.get('ATTENTION_GOAL')=='1'
OUT=ROOT/('goal_fit' if EXPLICIT else 'fit')
PROTOCOL=json.loads((ROOT/'attention_motor_protocol.json').read_text())
ALLOWED={i for name,ids in PROTOCOL['native_to_public_ids'].items() if name!='10' for i in ids[:6]}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def language():
    with np.load(ROOT/'text_clip.npz') as z:
        table=(z['tokens'].astype('float32')*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]
        return torch.tensor(table,device='cuda',dtype=torch.float32),z['sentences'].tolist()
def record(p,o):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def data(split):
    a=[[],[],[],[]];tasks=[];episodes=[];files={}
    for p in sorted((ROOT/'data').glob('*.npz')):
        part,tid,eid=p.stem.split('_');tid=int(tid);eid=int(eid)
        if split in ('train','validation'):
            if tid not in ALLOWED or part!=split:continue
        elif tid in ALLOWED:continue
        with np.load(p) as z:
            for col,k in zip(a,('rgb','robot','plan','actions')):col.append(z[k])
            n=len(z['ticks']);tasks.extend([tid]*n);episodes.extend([eid]*n)
        files[p.name]=sha(p)
    arr=[torch.from_numpy(np.concatenate(col)).cuda() for col in a]
    if EXPLICIT:arr.append(language()[0][tasks])
    return (arr,np.array(tasks),np.array(episodes),files)
def metrics(pred,target,mask=slice(None)):
    err=(pred[:,mask,:6]-target[:,mask,:6]).abs();jaw=(pred[:,mask,6]>0)!=(target[:,mask,6]>0)
    return dict(arm=float(err.mean()),jaw_error=float(jaw.float().mean()),score=float(err.mean()+.15*jaw.float().mean()))
@torch.no_grad()
def results(m,d):
    x,q,a,y=d[:4];pieces=[m(x[i:i+32],q[i:i+32],a[i:i+32],2,goal=d[4][i:i+32] if EXPLICIT else None)[0] for i in range(0,len(a),32)]
    plans=torch.cat(pieces);out={}
    for depth in (1,2):
        corr=plans[:,depth-1]-a
        scores={str(s):metrics(a+s*corr,y) for s in (0.,.25,.5,1.)}
        alpha=float(min(scores,key=lambda k:(scores[k]['score'],float(k))))
        out[depth]=dict(alpha=alpha,grid=scores,executed=metrics(a+alpha*corr,y,slice(0,8)),tail=metrics(a+alpha*corr,y,slice(8,None)))
    return out,plans
@torch.no_grad()
def causal(m,d):
    rgb,q,p,_=[x[:2] for x in d[:4]];rgb2=rgb.clone();rgb2[:,-1]=255-rgb2[:,-1]
    goal=d[4][:2] if EXPLICIT else None
    out,states,z=m(rgb,q,p,2,goal); _,_,zc=m(rgb2,q,p,2,goal)
    pp=p.clone();pp[:,5:]=pp[:,5:].flip(1)+.07
    altered,_,_=m(rgb,q,pp,2,goal)
    earlier=float((altered[:,:,:5]-out[:,:,:5]).abs().max());vision=float((z[:,:2]-zc[:,:2]).abs().max())
    assert earlier<2e-6 and vision<2e-6,(earlier,vision)
    return dict(later_actions_to_earlier_max=earlier,future_image_to_earlier_max=vision)
def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    (d,t,e,f),(v,vt,ve,vf)=data('train'),data('validation')
    record(OUT/'source.json',dict(train=len(t),validation=len(vt),train_tasks=sorted(set(map(int,t))),validation_tasks=sorted(set(map(int,vt))),
                                 train_episodes=len(set(e)),validation_episodes=len(set(ve)),train_files=f,validation_files=vf))
    x,q,a,y=d[:4]
    table,sentences=language() if EXPLICIT else (None,[])
    for seed in (11,22,33):
        for name,depth in [('one',1),('two',2),('shared',2)]:
            dest=OUT/f'{name}_{seed}.pt'; receipt=dest.with_suffix('.json')
            if receipt.is_file():continue
            torch.manual_seed(seed);random=np.random.default_rng(7130+seed);m=Refiner(depth,goal_conditioned=EXPLICIT).cuda();m.rm.copy_(q.mean(0));m.rs.copy_(q.std(0).clamp_min(.002))
            if EXPLICIT:m.goal_table.copy_(table)
            before=hashlib.sha256(b''.join(b.detach().cpu().numpy().tobytes() for b in m.parameters())).hexdigest()
            tx=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01);trace=[];draw=hashlib.sha256();start=time.monotonic()
            for step in range(1600):
                ii=random.choice(len(x),32);draw.update(ii.tobytes());out,path,_=m(x[ii],q[ii],a[ii],goal=d[4][ii] if EXPLICIT else None)
                if step==0:assert torch.equal(out[:,-1],a[ii])
                def loss(p):
                    return F.smooth_l1_loss(p[...,:6],y[ii,...,:6],beta=.15)+.2*F.smooth_l1_loss(p[...,6],y[ii,...,6],beta=.3)
                objective=loss(out[:,-1]) if name!='shared' else .5*(loss(out[:,0])+loss(out[:,1]))
                tx.zero_grad();objective.backward();total=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                if step in (0,1,199,799,1599):
                    trace.append(dict(step=step+1,objective=float(objective),grad=float(total),write_grad=float(m.write.weight.grad.norm()),
                                      camera_grad=float(m.visual[0].weight.grad.norm()),attention_grad=float(m.sequence.in_proj_weight.grad.norm())))
                tx.step()
            m.eval();cal,_=results(m,v);checks=causal(m,v)
            part=dest.with_suffix('.tmp');torch.save(m.state_dict(),part);part.replace(dest)
            record(receipt,dict(name=name,goal_conditioned=EXPLICIT,sentences=sentences,passes=depth,seed=seed,sha256=sha(dest),initial=before,draw_sha=draw.hexdigest(),updates=1600,seconds=time.monotonic()-start,
                                parameters=sum(p.numel() for p in m.parameters()),trace=trace,calibration=cal,causality=checks,step_zero_exact=True))
            print('done',seed,name,cal[depth]['alpha'],flush=True)
    record(OUT/'weights_lock.json',dict(source=sha(OUT/'source.json'),protocol=sha(ROOT/'attention_motor_protocol.json'),
                                       weights={p.stem:sha(p) for p in sorted(OUT.glob('*.pt'))},receipts={p.stem:sha(p) for p in sorted(OUT.glob('*.json')) if p.stem.split('_')[0] in ('one','two','shared')}))
    held,tt,ee,_=data('held');stats={};rows=[]
    for p in sorted(OUT.glob('*.pt')):
        m=Refiner.load(p,'cuda');_,pred=results(m,held);plan=held[2];target=held[3]
        for depth in (1,2):
            alpha=m.scales[depth];residual=pred[:,depth-1]-plan
            for scale,label in ((alpha,'source_alpha'),(1.,'raw'),(.25,'common025')):
                output=plan+scale*residual
                stats[f'{p.stem}/{depth}/{label}']=dict(alpha=scale,all=metrics(output,target),first8=metrics(output,target,slice(0,8)),by_task={int(task):metrics(output[tt==task],target[tt==task]) for task in np.unique(tt)})
    record(OUT/'held.json',dict(lock=sha(OUT/'weights_lock.json'),episodes=len(set(ee)),windows=len(tt),tasks=len(set(tt)),stock=metrics(held[2],held[3]),by_task_stock={int(task):metrics(held[2][tt==task],held[3][tt==task]) for task in np.unique(tt)},metrics=stats))
    (OUT/'complete').touch()
if __name__=='__main__':main()
