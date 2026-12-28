"""Adapt the full-width ACT while preserving the source motor exactly at initialization."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from actor import AttentionActor,Config
from data import Bank
from fit import objectives
from joint import JointActor,SEEDS
from protocol import sha
from renewal import marginal
from train_renewal import fields,eligible,validate

RULES=('stock','fixed','direct','turn')
LENGTH=30
WARM=10
INTERVAL=10
class StrongActor(JointActor):
    def __init__(self,rule):
        super().__init__('direct' if rule=='direct' else 'turn',Config(kind='bidi'))
        self.fusion_scale=nn.Parameter(torch.zeros(()))
        self.interval=INTERVAL
    def observe(self,z,q,prev,tick,lang):
        h=AttentionActor.mix(self,z,q,prev,tick,lang)
        path=(z-self.vm)/self.vs+self.expand(h)
        return h+self.fusion_scale*self.gather(path),path
    def mix(self,*args):return self.observe(*args)[0]

def register(root):
    cases=[dict(suite=s,task=i,init=j) for s in ('spatial','object','goal','10') for i in range(10) for j in ((2,13) if s=='goal' else (9,27))]
    spec=dict(cases=cases,rules=RULES,seeds=SEEDS,steps=3000,batch=10,checks=[750,1500,2250,3000],history=12,horizon=20,
       initial='Original 192-wide, three-layer revisable ACT trained for 18k source updates with its own registered source-validation selection. Identical source checkpoint for stock, fixed, direct and geometric variants within each seed. All twenty zero-latent native motor commands must match the original source motor exactly before any adaptation.',
       comparison='Stock fixed10, adapted fixed10, free-running direct gate, free-running full-dimensional turn, and a matched source-duration draw using the same trained turn motor. All adapted models retain the ACT action, pose and conditional latent losses as well as the exact prospective ordered execution loss. A learned scalar starts at zero so the new representation path exactly preserves the original decoder memory initially.',
       allocation='Eligible every tick at ages 2..19, forced refresh at the 20-command proposal horizon. Mean target one plan per ten controls. Checkpoints and thresholds selected solely on source validation. Physical loop rates reported explicitly.',
       transfer='Forty tasks, two fresh starts each. All ten LIBERO-10 tasks are absent from ACT demonstrations. For the 36 clean starts also in the released π0.5 protocol, compare complete goals only after all three first sensor hashes agree. The released policy has different pretraining exposure. No motor weight or instruction from π0.5 is given to this actor.')
    p=root/'strong_protocol.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(spec))
    else:p.write_text(json.dumps(spec,indent=2))
    return spec

@torch.no_grad()
def parity(net,old,bank):
    t=eligible(bank,'validation')[::257][:48];x=bank.batch(t,12,20)[0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        original=old.mix(*x);new,z=net.observe(*x)
        a=old.native(old.plan(original)[0].float());b=net.native(net.plan(new)[0].float())
    if not torch.equal(a,b) or not torch.equal(original,new):raise ValueError('Base motor changed before fitting')
    return dict(source_windows=len(t),memory_max_abs=float((original-new).abs().max()),native_command_max_abs=float((a-b).abs().max()))

def main(root, spec=None, complete=True):
    spec=register(root) if spec is None else spec
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    bank=Bank(root,('train','validation'));tr=eligible(bank,'train',LENGTH);va=eligible(bank,'validation',LENGTH)[::37]
    out=root/'strong_models';out.mkdir(exist_ok=True);lo,hi=bank.ranges['train']
    for seed in spec['seeds']:
        base=root/'strong_source'/f'bidi_{seed}.pt';receipt=base.with_suffix('.json')
        while not receipt.exists():time.sleep(15)
        r=json.loads(receipt.read_text());initial=sha(base);assert r['weights']==initial
        ck=torch.load(base,map_location='cpu',weights_only=True);original=AttentionActor(Config(**ck['config'])).cuda().eval();original.load_state_dict(ck['state'])
        for rule in spec['rules']:
            tag=f'{rule}_{seed}';lock=out/(tag+'.json');weight=out/(tag+'.pt')
            if lock.exists():assert sha(weight)==json.loads(lock.read_text())['weight'];continue
            torch.manual_seed(seed+197);net=StrongActor(rule).cuda().eval();missing=net.load_state_dict(ck['state'],strict=False)
            assert not missing.unexpected_keys and set(ck['state'])==set(original.state_dict())
            proof=parity(net,original,bank);torch.manual_seed(3000+seed)
            hist=[];best=float('inf');tmp=weight.with_suffix('.part')
            if rule=='stock':
                fixed=dict(loss=None,query_rate=.1,durations=[float(i==9) for i in range(20)],offset=0.,step=0)
                torch.save(dict(state=net.state_dict(),rule=rule,selected=fixed),tmp);tmp.replace(weight)
            else:
                gen=torch.Generator(device='cuda').manual_seed(seed+900);dual=.02
                opt=torch.optim.AdamW(net.parameters(),lr=.000042,weight_decay=.0003,fused=True)
                for i in range(1,spec['steps']+1):
                    net.train();t=tr[torch.randint(len(tr),(spec['batch'],),generator=gen,device='cuda')]
                    cost,score,bend,aux=fields(net,bank,t,LENGTH)
                    loss,q,_,mass=marginal(cost,score,bend,rule,net.cut_bias,net.cut_gain,warm=WARM,fixed_interval=INTERVAL)
                    # A separate uniformly sampled ACT observation retains supervision on episode edges.
                    at=torch.randint(lo,hi,(32,),generator=gen,device='cuda')
                    original_loss=objectives(net,bank.batch(at,12,20),True)[0]
                    diff=q-.1
                    total=loss+.1*aux+.32*original_loss+dual*diff+5*diff.square()
                    opt.zero_grad(set_to_none=True);total.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
                    dual=float(np.clip(dual+.08*float(diff.detach()),-1.,1.))
                    if i%375==0:print(tag,i,float(loss.detach()),float(q.detach()),float(net.fusion_scale.detach()),flush=True)
                    if i in spec['checks']:
                        ev=validate(net,bank,va,rule,length=LENGTH,interval=INTERVAL,warm=WARM);ev['step']=i;hist.append(ev)
                        if ev['loss']<best:
                            best=ev['loss'];torch.save(dict(state=net.state_dict(),rule=rule,selected=ev),tmp);tmp.replace(weight)
            payload=dict(weight=sha(weight),initial_weight=initial,initial_parity=proof,protocol=sha(root/'strong_protocol.json'),checks=hist)
            tmp=lock.with_suffix('.part');tmp.write_text(json.dumps(payload,indent=2));tmp.replace(lock)
    if complete:
        (root/'strong_fit.complete').write_text('All strong motor comparisons frozen.\n')
if __name__=='__main__':
    if sys.argv[1]=='register':register(Path(sys.argv[2]))
    else:main(Path(sys.argv[2]))
