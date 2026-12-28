"""Train the mixer, boundary and ordered motor decoder from the same trajectory loss."""
import hashlib,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from data import Bank
from joint import JointActor,CANDIDATES,distribution,ordered_cost
from protocol import protocol,sha

def batch(bank,t):
    d=bank.fields;starts=t[:,None]+t.new_tensor((0,)+CANDIDATES)
    init=d['begin'][t];end=d['end'][t]
    assert (starts[:,-1]+1<=end).all()
    s=starts.flatten()
    ix=(s[:,None]+torch.arange(-7,1,device='cuda')).maximum(d['begin'][s,None])
    pos=ix-d['begin'][s,None]
    q=d['pose'][ix];v=d['visual'][ix].float()
    prev=d['action'][(ix-1).clamp_min(0)]*(pos>0)[...,None]
    x=(v,q,prev,pos,bank.language[d['task'][s]])
    path=d['action'][t[:,None]+torch.arange(12,device='cuda')]
    later=s[:,None]+s.new_tensor([1,4])
    ok=later<=d['end'][s,None];later=later.minimum(d['end'][s,None])
    acidx=(s[:,None]+torch.arange(4,device='cuda')).minimum(d['end'][s,None])
    return x,path,(d['visual'][later].float()-v[:,-1:],d['pose'][later]-q[:,-1:],d['action'][acidx],ok)

def terms(model,bank,t):
    x,target,aux=batch(bank,t);b=len(t)
    target=(target-model.am)/model.astd
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        mem,z=model.observe(*x)
        score,bend=model.hazard(mem,z)
        plans=model.plan(mem)[0].float().reshape(b,6,10,7)
    costs=ordered_cost(plans,target)
    logits=score.reshape(b,6)[:,1:]
    w=distribution(logits,model.method)
    expected=(w*costs).sum(1)
    # All six launch opportunities have a supervised ordered plan, including rarely visited branches.
    loss=expected.mean()+.18*costs.mean()
    physical=None
    if model.method=='inertial_turn':
        dz,dq,actions,ok=aux
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            pred=model.predict_displacement(mem,(actions-model.am)/model.astd).float()
        target_delta=torch.cat([dz/model.vs,dq/model.qs],-1)
        err=F.smooth_l1_loss(pred,target_delta,reduction='none')
        physical=((err[:,:,:2304].mean(-1)+err[:,:,2304:].mean(-1))*.5*ok).sum()/ok.sum().clamp_min(1)
        loss=loss+.20*physical
    return loss,expected.detach(),w.detach(),costs.detach(),bend.detach().reshape(b,6)[:,1:]

def eligible(bank,split):
    lo,hi=bank.ranges[split];x=torch.arange(lo,hi,device='cuda')
    return x[x+11<=bank.fields['end'][x]]
@torch.no_grad()
def validation(model,bank,t):
    model.eval();tot=0;weights=[];bend=[];cost=[]
    for chunk in t.split(24):
        _,err,w,cs,b=terms(model,bank,chunk);tot+=float(err.sum());weights.append(w);bend.append(b);cost.append(cs)
    probs=torch.cat(weights);cs=torch.cat(cost)
    return dict(loss=tot/len(t),duration_weights=probs.mean(0).tolist(),mean_bend=float(torch.cat(bend).mean()),
        expected_oracle=float(cs.min(1).values.mean()),fixed6_error=float(cs[:,2].mean()),examples=len(t))

def main(root,measured=False):
    if not measured:protocol(root)
    spec=json.loads((root/'protocol.json').read_text());torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    bank=Bank(root,('train','validation'));tr=eligible(bank,'train');va=eligible(bank,'validation')[::19]
    torch.manual_seed(11);base=JointActor('fixed');bank.normalize(base)
    norms={k:getattr(base,k).cpu().clone() for k in ('am','astd','qm','qs','vm','vs')}
    for seed in spec['seeds']:
        for method in spec['methods']:
            tag=f'{method}_{seed}';path=root/'models'/(tag+'.pt');lock=root/'locks'/(tag+'.json')
            if lock.exists():assert sha(path)==json.loads(lock.read_text())['weight'];continue
            torch.manual_seed(seed);net=JointActor(method,demo_hz=spec.get('demo_hz',20.)).cuda()
            for k,v in norms.items():getattr(net,k).copy_(v)
            opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.01,fused=True)
            rng=torch.Generator(device='cuda').manual_seed(seed);best=float('inf');history=[];batch_hash=hashlib.sha256()
            for i in range(1,spec['steps']+1):
                net.train();t=tr[torch.randint(len(tr),(spec['batch'],),generator=rng,device='cuda')]
                batch_hash.update(t.cpu().numpy().tobytes())
                rate=.00032*min(1,i/180)*(1-.72*(i/spec['steps']))
                for pg in opt.param_groups:pg['lr']=rate
                loss,*_=terms(net,bank,t)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
                if i%500==0:print(tag,i,float(loss.detach()),flush=True)
                if i in spec['validation']:
                    result=validation(net,bank,va);result['step']=i;history.append(result)
                    if result['loss']<best:
                        best=result['loss'];temp=path.with_suffix('.part')
                        torch.save(dict(state=net.state_dict(),method=method,seed=seed,selected=result),temp);temp.replace(path)
            record=dict(weight=sha(path),protocol=sha(root/'protocol.json'),batch_schedule=batch_hash.hexdigest(),history=history)
            tmp=lock.with_suffix('.part');tmp.write_text(json.dumps(record,indent=2));tmp.replace(lock);print('frozen',tag,flush=True)
    (root/'fit.complete').write_text('All registered models frozen.\n')
if __name__=='__main__':main(Path(sys.argv[1]),'--measured' in sys.argv)
