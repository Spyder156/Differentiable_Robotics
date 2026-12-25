"""Regenerate both plans and evaluate all eleven feasible split costs on the same observations."""
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
from anchor import D
from train import prior
from dense_model import BLOCK,FIRST,LAST


def observed(net,episodes):
    z,q,a=[pad_sequence([e[k] for e in episodes],batch_first=True) for k in ('z','q','a')];prev=F.pad(a[:,:-1],(0,0,1,0));h,_=net.sequence(z,q,prev);return z,q,a,h


@torch.inference_mode()
def reference_histories(episodes,model,pol):
    for start in range(0,len(episodes),16):
        es=episodes[start:start+16];z,_,_,h=observed(model,es);n,T,_=z.shape;scene=z[:,0];K=(T+9)//10;mem=z.new_zeros(n,K,2*D);bases=[];br=torch.arange(n,device=z.device)
        for k in range(K):
            count=torch.full((n,),k,device=z.device,dtype=torch.long);base=prior(pol,scene,mem[:,:k],count);move=model.destination_move(base,h[:,10*k]);mem[:,k]=torch.cat((z[:,10*k],move),-1);bases.append(base)
        bases=torch.stack(bases,1)
        for j,e in enumerate(es):
            n=(len(e['a'])+9)//10;e['memory']=mem[j,:n].clone();e['bases']=bases[j,:n].clone()


def gather_blocks(episodes,starts):
    z=torch.stack([e['z'][s:s+BLOCK] for e,s in zip(episodes,starts)]);a=torch.stack([e['a'][s:s+BLOCK] for e,s in zip(episodes,starts)]);return z,a


def window_context(net,episodes,starts,mode):
    es=[{k:e[k][:s+BLOCK] for k in ('z','q','a')} for e,s in zip(episodes,starts)];z,q,a,h=observed(net,es);br=torch.arange(len(es),device=z.device);t=torch.as_tensor(starts,device=z.device)[:,None]+torch.arange(BLOCK,device=z.device);scores=net.scores(h,'free' if mode=='free' else 'geometry');return h[br[:,None],t],scores[br[:,None],t]


def curves(net,pol,decoder,episodes,starts,h,norm,common=False):
    z,a=gather_blocks(episodes,starts);B=len(z);dev=z.device;br=torch.arange(B,device=dev);t10=torch.as_tensor(starts,device=dev)//10;first=torch.stack([e['bases'][s//10] for e,s in zip(episodes,starts)]);disp=net.destination_move(first,h[:,0]);origin=z[:,0]
    if common:second=torch.stack([e['bases'][s//10+1] for e,s in zip(episodes,starts)])
    else:
        mem=z.new_zeros(B,int(t10.max())+1,2*D)
        for i,(e,s) in enumerate(zip(episodes,starts)):mem[i,:s//10]=e['memory'][:s//10]
        mem[br,t10]=torch.cat((origin,disp.detach()),-1);second=prior(pol,torch.stack([e['z'][0] for e in episodes]),mem,t10+1)
    truth=(a-norm['a_mean'])/norm['a_std'];mask=torch.zeros(B,LAST,device=dev,dtype=torch.bool);first_actions=decoder(z[:,:LAST],origin+disp,origin,mask);first_errors=(first_actions-truth[:,:LAST]).abs().mean(-1).cumsum(1)
    cand=torch.arange(FIRST,LAST+1,device=dev);C=len(cand);lengths=BLOCK-cand;offset=torch.arange(LAST,device=dev);idx=(cand[:,None]+offset).clamp(max=BLOCK-1);valid=offset[None]<lengths[:,None];orig=z[:,cand];move=net.destination_move(second[:,None].expand(-1,C,-1),h[:,cand]);frames=z[:,idx].reshape(B*C,LAST,D);plan=(orig+move).reshape(B*C,D);origin=orig.reshape(B*C,D);mask=(~valid)[None].expand(B,-1,-1).reshape(B*C,LAST);pred=decoder(frames,plan,origin,mask).reshape(B,C,LAST,7);err=(pred-truth[:,idx]).abs().mean(-1);return (first_errors[:,cand-1]+(err*valid).sum(-1))/BLOCK
