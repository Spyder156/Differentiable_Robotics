"""Check genuine geometry/clock streaming invariants on actual recorded source signals."""
import numpy as np
import torch
from model import IntentMotor
from return_demo import DemoBank
from return_gate_policy import GateIssuer,GatePolicy,calibrate
from return_policy import ReturnPolicy
from return_protocol import H,write


def run(root):
    torch.set_num_threads(1)
    m=IntentMotor.load(root/'models/intention_11_300.pt','cpu').requires_grad_(False)
    bank=DemoBank(root);results={}
    for mode in ('signed','direct'):
        issuer=GateIssuer(m,mode,11);cal=calibrate(issuer,bank,'cpu')
        max_actions=0.;max_logits=0.;n=0;query=0;hazards=0
        for i in (0,len(bank.rows)//2,len(bank.rows)-1):
            h=bank.rows[i][0];live=GatePolicy(m,issuer,'cpu',0.,218)
            fixed=GatePolicy(m,issuer,'cpu',0.,218,clock='fixed')
            ref=ReturnPolicy(m,issuer,'cpu');open_at=[]
            for t in range(len(h)):
                x=torch.from_numpy(h[t])
                a,_=fixed.step_base(x,t);b,_=ref.step_base(x,t)
                max_actions=max(max_actions,float(np.max(abs(a-b))))
                c,log=live.step_base(x,t)
                if log['start']:open_at.append(t)
                if live.hazard_record is not None:
                    hist,held,z,e,tick=live.hazard_record
                    with torch.no_grad():raw=float(issuer.logits(torch.from_numpy(hist)[None],torch.from_numpy(held)[None]))
                    max_logits=max(max_logits,abs(raw-z));hazards+=1
            n+=len(h);query+=len(open_at)
            for block in range(len(h)//20):
                p=np.asarray([x%20 for x in open_at if x//20==block]);assert len(p)==2 and p[0]==0 and 5<=p[1]<=15
        assert max_actions<1e-5 and max_logits<1e-5 and abs(cal['expected_phase']-10)<1e-4
        results[mode]=dict(actual_source_ticks=n,openings=query,stochastic_candidates=hazards,
            max_same_issuer_fixed10_error=max_actions,max_streamed_versus_replayed_logit_error=max_logits,
            source_mean_initial_second_phase=cal['expected_phase'])
    write(root/'return_gate/source_runtime_verified.json',results,True)


if __name__=='__main__':run(H)
