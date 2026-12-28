"""Shared source-only ordered action objective; candidate boundaries are never mixed in action space."""
import hashlib,json,sys,time
from pathlib import Path
import torch
from data import Bank
from fit_joint import eligible
from joint import CANDIDATES,distribution,ordered_cost
from paths import PhysicalActor
from protocol_time import sha,main as register

def sample(bank,t):
    d=bank.fields;s=(t[:,None]+t.new_tensor((0,)+CANDIDATES)).flatten()
    ix=(s[:,None]+torch.arange(-9,1,device='cuda')).maximum(d['begin'][s,None]);p=ix-d['begin'][s,None]
    return (d['visual'][ix].float(),d['pose'][ix],d['action'][(ix-1).clamp_min(0)]*(p>0)[...,None],p.float()*.1,bank.language[d['task'][s]]),d['action'][t[:,None]+torch.arange(12,device='cuda')]

def term(model,bank,t):
    x,goal=sample(bank,t);b=len(t)
    with torch.autocast('cuda',torch.bfloat16):
        m,e,pad,bend,valid=model.encode(*x);score=model.clock(m,bend,valid)
        plan=model.decode(m,pad).float().reshape(b,6,10,7)
    cost=ordered_cost(plan,(goal-model.am)/model.astd);w=distribution(score.reshape(b,6)[:,1:],model.method)
    expected=(w*cost).sum(1)
    return expected.mean()+.18*cost.mean(),expected.detach(),w.detach(),cost.detach(),bend.reshape(b,6)[:,1:].detach()

@torch.no_grad()
def validate(model,bank,t):
    model.eval();val=[];probs=[];cost=[];bend=[]
    for v in t.split(24):
        _,a,w,c,b=term(model,bank,v);val.append(a);probs.append(w);cost.append(c);bend.append(b)
    cs=torch.cat(cost)
    return dict(loss=float(torch.cat(val).mean()),duration_weights=torch.cat(probs).mean(0).tolist(),oracle=float(cs.min(1).values.mean()),fixed_loss=float(cs[:,2].mean()),mean_bend=float(torch.cat(bend).mean()),n=len(t))

def main(root):
    import fcntl
    lock_file=(root/'fit_process.lock').open('a');fcntl.flock(lock_file.fileno(),fcntl.LOCK_EX)
    if (root/'fit.complete').is_file():return
    register(root);spec=json.loads((root/'protocol.json').read_text())
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');bank=Bank(root,('train','validation'))
    assert [len(bank.episodes[k]) for k in ('train','validation')]==[1183,131]
    tr=eligible(bank,'train');va=eligible(bank,'validation')[::19]
    torch.manual_seed(11);base=PhysicalActor('physical_turn');bank.normalize(base)
    norms={k:getattr(base,k).cpu().clone() for k in ('am','astd','qm','qs','vm','vs')}
    for seed in spec['seeds']:
        for mode in spec['modes']:
            tag=f'{mode}_{seed}';pt=root/'models'/(tag+'.pt');receipt=root/'locks'/(tag+'.json')
            if receipt.exists():assert sha(pt)==json.loads(receipt.read_text())['weight'];continue
            torch.manual_seed(seed);m=PhysicalActor(mode).cuda();t0=time.monotonic()
            for k,v in norms.items():getattr(m,k).copy_(v)
            opt=torch.optim.AdamW(m.parameters(),lr=.00032,weight_decay=.01,fused=True)
            gen=torch.Generator(device='cuda').manual_seed(seed);history=[];best=1e9;batches=hashlib.sha256()
            for i in range(1,spec['steps']+1):
                m.train();t=tr[torch.randint(len(tr),(spec['batch'],),device='cuda',generator=gen)];batches.update(t.cpu().numpy().tobytes())
                for group in opt.param_groups:group['lr']=.00032*min(1,i/180)*(1-.72*i/spec['steps'])
                loss,*_=term(m,bank,t);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
                if i==50 or i%500==0:print(tag,i,float(loss.detach()),round(time.monotonic()-t0,1),flush=True)
                if i in spec['select']:
                    d=validate(m,bank,va);d['step']=i;history.append(d)
                    if d['loss']<best:
                        best=d['loss'];temp=pt.with_suffix('.part');torch.save(dict(state=m.state_dict(),variant=mode,seed=seed,selected=d),temp);temp.replace(pt)
            out=dict(weight=sha(pt),protocol=sha(root/'protocol.json'),batch_schedule=batches.hexdigest(),history=history,seed=seed,mode=mode,examples=spec['steps']*spec['batch'],seconds=time.monotonic()-t0)
            tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(out,indent=2));tmp.replace(receipt);print("frozen",tag,out['seconds'],flush=True)
    (root/'fit.complete').touch()
if __name__=='__main__':main(Path(sys.argv[1]))
