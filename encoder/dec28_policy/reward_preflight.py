"""Functional test on expert sensor windows and artificial signs. Produces no scientific endpoint."""
import json
import torch
from reward_fit import terms,forward,gradients
from reward_source import SIGMA
from train_actor import ROOT,Bank,language
from joint import Blocks,System


def run():
    rows=json.loads((ROOT/'data/design.json').read_text())['splits']['validation']
    bank=Blocks(Bank(ROOT,rows,'dino'));lang=language(ROOT)
    raw,q,prev,task,truth=bank.get(torch.arange(20,device='cuda')*19,lang)
    sigma=torch.tensor(SIGMA,device='cuda');t=torch.arange(20,device='cuda')
    b=dict(raw=raw,q=q,prev=prev,task=task,valid=torch.ones_like(raw[:,:20,0,0],dtype=torch.bool))
    b['taken']=((t==0)|(t==10))[None].expand(len(q),-1).float()
    b['eligible']=((t>=6)&(t<=10))[None].expand(len(q),-1)
    b['adv']=torch.stack([torch.linspace(-1,1,len(q),device='cuda'),torch.linspace(1,-1,len(q),device='cuda')],1)
    cp=torch.load(ROOT/'joint/joint_11.pt',weights_only=True);net=System('joint').cuda().train();net.load_state_dict(cp['weights'])
    with torch.no_grad():s,mu,z=forward(net,b,cp['threshold'],False)
    # A terminal block may end before the learned second launch occurs.
    truncated={**b,'valid':b['valid'].clone(),'taken':b['taken'].clone()}
    truncated['valid'][:,9:]=False
    truncated['taken'][:,1:]=0
    with torch.no_grad():_,partial_mu,_=forward(net,truncated,cp['threshold'],False)
    assert torch.equal(partial_mu[:,:9],mu[:,:9])
    b.update(oldlogit=s,oldmu=mu,sample=mu+torch.randn_like(mu)*sigma)
    for blocked in (False,True):
        g,m,kg,km,_=terms(net,b,(s,mu),cp['threshold'],blocked,sigma)
        assert abs(float(kg.detach()))<1e-6 and abs(float(km.detach()))<1e-6
        audit=gradients(net,b,(s,mu),cp['threshold'],blocked,sigma)
        assert bool(audit['terminal_clock']['frame'])!=blocked and audit['terminal_motor']['frame']>0
        assert audit['terminal_clock']['command_head']==0 and audit['terminal_motor']['clock']==0
    print('Functional test passed on expert windows. No real terminal outcome was used or reported.')


if __name__=='__main__':run()
