"""Test whether the repaired actor retains instruction, command and robot feedback sensitivity."""
from audit_time import R,assemble,stat,write
from protocol_time import sha
from paths import PhysicalActor
import numpy as np
import torch,time

@torch.inference_mode()
def compare(model,rows):
    bucket={}
    for i in range(0,len(rows),32):
        b=rows[i:i+32];Z,Q,U,T,L=[torch.as_tensor(np.stack([r[k] for r in b]),device='cuda').float() for k in range(2,7)]
        # Rotate through distinct instruction names in the common tape gallery, independent of outcomes.
        donors=[next(rr[6] for rr in rows[(i+j+1):]+rows[:(i+j+1)] if not np.array_equal(rr[6],v[6])) for j,v in enumerate(b)]
        donor=torch.as_tensor(np.stack(donors),device='cuda').float()
        qfixed=Q.clone();qfixed[:,:,-2:]=Q[:,-1:,-2:]
        ufixed=U.clone();ufixed[...,6]=U[:,-1:,6]
        spat=Z[:,-1:].expand_as(Z)
        def call(z,q,u,l):
            with torch.autocast('cuda',torch.bfloat16):
                m,e,pad,bend,ok=model.encode(z,q,u,T*.05,l);a=model.native(model.decode(m,pad).float());p=model.clock(m,bend,ok).sigmoid()
            return e[:,-1].float(),a,p,bend
        z,a,p,h=call(Z,Q,U,L)
        for tag,cond in [('different_instruction',(Z,Q,U,donor)),('hold_measured_finger_history',(Z,qfixed,U,L)),
                         ('hold_previous_grip_command_history',(Z,Q,ufixed,L)),('hold_visual_history',(spat,Q,U,L))]:
            e,cmd,pr,bend=call(*cond)
            met={'last_full_state_l2':(e-z).norm(dim=-1),'ordered_arm_mae':(cmd[...,:6]-a[...,:6]).abs().mean((1,2)),
                 'ordered_grip_sign_disagreement':((cmd[...,6]>0)!=(a[...,6]>0)).float().mean(1),'absolute_bend_change':(bend-h).abs(),'absolute_launch_probability_change':(pr-p).abs()}
            for k,v in met.items():bucket.setdefault(tag+'/'+k,[]).extend(v.tolist())
    return {k:stat(v) for k,v in bucket.items()}

def main():
    torch.set_num_threads(1);rows=[r for r in assemble() if r[1] in (24,48,96,144)]
    dst=R/'conditioning';dst.mkdir(exist_ok=True)
    while len(list(dst.glob('*.json')))<18:
        for pt in sorted((R/'models').glob('*.pt')):
            fn=dst/(pt.stem+'.json')
            if fn.exists() or not (R/'locks'/(pt.stem+'.json')).exists():continue
            ck=torch.load(pt,map_location='cpu',weights_only=True);net=PhysicalActor(ck['variant']).cuda().eval();net.load_state_dict(ck['state'])
            write(fn,dict(weight=sha(pt),cases=80,windows=len(rows),label='Outcome-free same-history sensitivity. Instruction donation changes task embedding only. History-holds preserve the current feedback value. A changed action is sensitivity, not evidence that it is correct for an alternate goal.',metrics=compare(net,rows)))
        if len(list(dst.glob('*.json')))<18:time.sleep(20)
    (R/'conditioning.complete').touch()
if __name__=='__main__':main()
