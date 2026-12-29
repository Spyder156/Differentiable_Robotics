"""Train one causal surface on expected terminal success at two genuine physical decisions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from third_model import Surface,center_scale,load_npz,prep,sha,signed_turn


SEEDS=(11,22,33)
KINDS=("angle_true","direct_true","magnitude_true")


def flatten(packet):
    return {k:packet[k].reshape(-1,*packet[k].shape[2:]) for k in ("exterior","wrist","fingers","language")}


def objective(e,l,rewards):
    early=(3*e).sigmoid();late=(3*l).sigmoid()
    a,b,c=rewards.T
    return early*a+(1-early)*(late*b+(1-late)*c)


def check_grad(m,s,lang,ref,cal,kind,rewards):
    scores=m(s,lang,ref,cal,kind).reshape(-1,2)
    e,l=scores[:,0],scores[:,1]
    J=objective(e,l,rewards).mean()
    de,dl=torch.autograd.grad(J,(e,l),retain_graph=True)
    ge=torch.autograd.grad(e,m.obs.weight,grad_outputs=de,retain_graph=True)[0]
    gl=torch.autograd.grad(l,m.obs.weight,grad_outputs=dl)[0]
    with torch.no_grad():
        p=(3*e).sigmoid();q=(3*l).sigmoid();r,v,c=rewards.T
        expected_e=3*p*(1-p)*(r-q*v-(1-q)*c)/len(e)
        expected_l=(1-p)*3*q*(1-q)*(v-c)/len(e)
        error=float(max((de-expected_e).abs().max(),(dl-expected_l).abs().max()))
        assert error<3e-7
        changed=s.clone();changed[:,13:]=changed[:,13:].flip(1)
        leak=float((m.path(s,lang)[:,:13]-m.path(changed,lang)[:,:13]).abs().max())
        assert leak<1e-6
        return dict(early_input_projection_gradient=float(ge.norm()),late_input_projection_gradient=float(gl.norm()),
                  early_utility_gradient=float(de.norm()),late_utility_gradient=float(dl.norm()),
                  analytical_gradient_max_absolute_error=error,future_to_prefix_max=leak)


def learn(folder):
    source=load_npz(folder/"source.npz");assert len(source["ids"])==36
    src=flatten(source);x,z,_=prep(src,src);lang=x["language"]
    rewards=torch.tensor(source["returns"],device="cuda")
    assert rewards.shape==(36,3) and ((rewards==0)|(rewards==1)).all()
    turns=signed_turn(z);_,vectors=torch.linalg.eigh((turns@turns.T).double())
    ref=F.normalize((turns.double().T@vectors[:,-1]).float(),dim=0)
    if (turns.mean(0)@ref)<0:ref=-ref
    cal=dict(angle=center_scale(turns@ref),direct=center_scale(z[:,-1]@ref),magnitude=center_scale(turns.norm(dim=-1)))
    torch.save(dict(ref=ref.cpu(),cal=cal),folder/"reference.pt");audit={}
    for seed in SEEDS:
        schedule=np.random.default_rng(9203+seed).integers(0,len(rewards),(300,24))
        for kind in KINDS:
            torch.manual_seed(seed);m=Surface().cuda().train();opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
            for step,idx in enumerate(schedule):
                ids=torch.as_tensor(idx,device="cuda")
                paired=torch.stack((2*ids,2*ids+1),dim=1).flatten()
                val=m(z[paired],lang[paired],ref,cal,kind).reshape(-1,2)
                J=objective(val[:,0],val[:,1],rewards[ids]).mean()
                opt.zero_grad(set_to_none=True);(-J).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                if step==5: gradients=check_grad(m,z,lang,ref,cal,kind,rewards)
            with torch.no_grad():
                v=m(z,lang,ref,cal,kind).reshape(-1,2);expected=objective(v[:,0],v[:,1],rewards)
                h=torch.where(v[:,0]>0,rewards[:,0],torch.where(v[:,1]>0,rewards[:,1],rewards[:,2]))
                audit[kind+str(seed)]=dict(gradient=gradients,source_expected_return=float(expected.mean()),source_hard_goals=int(h.sum()),
                          parameters=sum(p.numel()for p in m.parameters()),schedule=hashlib.sha256(schedule.tobytes()).hexdigest())
            torch.save(m.cpu().state_dict(),folder/f"{kind}_{seed}.pt")
    (folder/"audit.json").write_text(json.dumps(dict(source=sha(folder/"source.npz"),study=sha(folder/"timing_protocol.json"),
            code=sha(Path(__file__)),api=sha(Path(__file__).with_name("third_model.py")),models=audit,source_cases=36,
            source_early_vs_late_discordance=int((rewards[:,0]!=rewards[:,1]).sum()),source_carry_vs_late_discordance=int((rewards[:,2]!=rewards[:,1]).sum()),
            reference=cal,train_objective="negative exact terminal expectation"),indent=2))


@torch.no_grad()
def infer(folder):
    src=flatten(load_npz(folder/"source.npz"));packet=load_npz(folder/"new.npz")
    assert set(packet)=={"exterior","wrist","fingers","language","ids"} and len(packet["ids"])==54
    x,z,_=prep(src,flatten(packet));lang=x["language"];rk=torch.load(folder/"reference.pt",weights_only=True)
    ref=rk["ref"].cuda();cal=rk["cal"];mu,sd=cal["angle"]
    intact=torch.tanh(((signed_turn(z)@ref)-mu)/sd).reshape(-1,2).cpu().numpy()
    predicted={"angle_intact":np.repeat(intact[None],3,axis=0)}
    for kind in KINDS:
        per=[]
        for seed in SEEDS:
            m=Surface().cuda().eval();m.load_state_dict(torch.load(folder/f"{kind}_{seed}.pt",weights_only=True))
            # Matching a stream, each opportunity is a separate evaluation of the same frozen mixer.
            windows=[]
            for stage in (0,1):
                windows.append(m(z[stage::2],lang[stage::2],ref,cal,kind).cpu().numpy())
            per.append(np.stack(windows,axis=-1))
        predicted[kind]=np.stack(per)
    rows=[]
    for i,key in enumerate(packet["ids"]):
        early={k:float(v[:,i,0].astype("d").mean())for k,v in predicted.items()}
        late={k:float(v[:,i,1].astype("d").mean())for k,v in predicted.items()}
        per={k:dict(early=v[:,i,0].tolist(),late=v[:,i,1].tolist())for k,v in predicted.items()}
        rows.append(dict(id=str(key),early_utilities=early,late_utilities=late,
                         choices={k:"early_retry" if u>0 else ("late_retry" if late[k]>0 else "carry")for k,u in early.items()},
                         per_seed=per))
    (folder/"decisions.json").write_text(json.dumps(dict(seeds=SEEDS,models=list(predicted),primary=["angle_true","direct_true"],
          packet=sha(folder/"new.npz"),rows=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    (learn if sys.argv[1]=="fit" else infer)(Path(sys.argv[2]))
