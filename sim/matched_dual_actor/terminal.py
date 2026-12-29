"""Use real fork goals to train clock-only visual/temporal observer copies, keeping the motor intact."""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import DualActor

FIELDS=('front','wrist','q','prev','language','plan','age')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_tar():
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as t:
        return {item.name:t.extractfile(item).read() for item in t if item.isfile()}


def write_tar(items):
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as t:
        for name,raw in items.items():
            info=tarfile.TarInfo(name);info.size=len(raw);t.addfile(info,io.BytesIO(raw))


def json_bytes(obj):
    return (json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()


def model_dict(data):
    return torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)


def checkpoint(**fields):
    buf=io.BytesIO();torch.save(fields,buf)
    return buf.getvalue()


def sensor_data(raw,device,source):
    field=set(FIELDS)|{'id'}
    if source:field|={'goals','fit'}
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        assert set(f.files)==field,(f.files,field)
        ids=f['id'].astype(str).tolist()
        arrays={k:torch.as_tensor(f[k].copy(),device=device) for k in field-{'id'}}
    assert len(set(ids))==len(ids)
    return ids,arrays


def state_sha(values):
    h=hashlib.sha256()
    for k,v in sorted(values.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def logits(model,d):
    return model.scores(tuple(d[k].float() for k in FIELDS[:5]),d['plan'].float(),d['age'].long())


def subset(d,mask):
    return {k:v[mask]for k,v in d.items()}


def describe(z,y):
    d=y[:,0]-y[:,1];p=z.sigmoid()
    return {'n':len(z),'terminal_contrasts':int((d!=0).sum()),'now':int((z>0).sum()),
            'expected_goal':float((y[:,1]+p*d).mean()),'hard_goals':int(torch.where(z>0,y[:,0],y[:,1]).sum())}


def fit_arm(raw,d,mode,access,device):
    base=model_dict(raw);assert base['mode']=='fixed'
    m=DualActor(mode).to(device);m.load_state_dict(base['state'])
    for name,p in m.named_parameters():
        clock_name=name.split('.')[0] in ('plan','path','direction','offset')
        p.requires_grad_(clock_name or (access=='observer' and not name.startswith('motor.')))
    active={k:p for k,p in m.named_parameters() if p.requires_grad}
    opt=torch.optim.AdamW(active.values(),lr=.0005,weight_decay=0.)
    tr=subset(d,d['fit'].bool());va=subset(d,~d['fit'].bool())
    reward=tr['goals'][:,0].float()-tr['goals'][:,1].float()
    with torch.no_grad():
        m.offset.sub_(logits(m,tr).median())
        reference=logits(m,tr).detach()
    best=(-np.inf,0);winner=None;checks=[];grad=None
    for step in range(101):
        z=logits(m,tr);p=z.sigmoid()
        if step in (0,10,30,60,100):
            with torch.no_grad():
                v=describe(logits(m,va),va['goals'].float());train=describe(z,tr['goals'].float())
            checks.append(dict(step=step,train=train,validation=v))
            key=(v['expected_goal'],-step)
            if key>best:
                best=key;winner={k:x.detach().clone().cpu()for k,x in m.state_dict().items()}
        if step==100:break
        utility=-(reward*p).mean()
        baseline=(p*(z-reference)+F.softplus(reference)-F.softplus(z)).mean()
        kl=baseline.detach()+((z-z.detach())*(p*(1-p)*(z-reference)).detach()).mean()
        opt.zero_grad(set_to_none=True);(utility+.03*kl).backward()
        if step==0:
            groups={}
            for name,param in active.items():
                if param.grad is None:continue
                key='.'.join(name.split('.')[:2]) if name.startswith('visual.') else name.split('.')[0]
                groups[key]=groups.get(key,0)+float(param.grad.detach().square().sum())
            grad={k:v**.5 for k,v in groups.items()}
            if reward.abs().sum() and access=='observer':
                assert all(grad.get(k,0)>0 for k in ('visual.0','visual.1','qkv','path')),grad
        opt.step()
    final={k:x.detach().cpu()for k,x in m.state_dict().items()}
    frozen={k:v for k,v in base['state'].items() if k.startswith('motor.')}
    assert state_sha(frozen)==state_sha({k:v for k,v in final.items() if k in frozen})
    if not reward.abs().sum():assert best[1]==0 and not any(grad.values())
    ck=checkpoint(mode=mode,clock_state=winner,action_motor_sha256=digest(raw))
    fin=checkpoint(mode=mode,clock_state=final,action_motor_sha256=digest(raw))
    delta={k:float((winner[k]-v).float().square().sum().sqrt())for k,v in base['state'].items() if k in active and (k.startswith('visual.') or k.startswith('qkv.'))}
    c=dict(mode=mode,access=access,trainable_parameters=sum(p.numel()for p in active.values()),selected=-best[1],
           exact_parent_action_motor_sha256=digest(raw),original_action_tensor_sha256=state_sha(base['state']),
           own_forecast_head_unchanged=True,source_initial_gradient_l2=grad,selected_visual_change_l2=delta,
           checkpoints=checks,sha256=digest(ck),final100_sha256=digest(fin))
    return ck,fin,c


def main(role,device):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    data=read_tar();out={};start=time.time()
    if role=='fit':
        ids,source=sensor_data(data['source.npz'],device,True)
        frozen={}
        for access in ('readout','observer'):
            for mode in ('direct','turn'):
                key=f'{access}_{mode}';ck,fin,receipt=fit_arm(data['fixed_11.pt'],source,mode,access,device)
                out[key+'.pt']=ck;out[key+'_final100.pt']=fin
                out[key+'.json']=json_bytes(receipt);frozen[key]=digest(ck)
        out['weights_lock.json']=json_bytes(dict(source_sha256=digest(data['source.npz']),ids=ids,actor_sha256=digest(data['fixed_11.pt']),
            clock_weights=frozen,training_seconds=time.time()-start,built_utc=time.time(),code_sha256=digest(Path(__file__).read_bytes())))
    else:
        ids,obs=sensor_data(data['observed.npz'],device,False)
        rows=[dict(id=i,utilities={},choices={}) for i in ids];weight_hashes={}
        for name,blob in sorted(data.items()):
            if not name.endswith('.pt'):continue
            ck=model_dict(blob);m=DualActor(ck['mode']).to(device);m.load_state_dict(ck['clock_state']);m.eval()
            with torch.no_grad():z=logits(m,obs).cpu().tolist()
            method=name[:-3];weight_hashes[method]=digest(blob)
            for row,v in zip(rows,z):row['utilities'][method]=float(v);row['choices'][method]='now' if v>0 else 'wait'
        out['decisions.json']=json_bytes(dict(rows=rows))
        out['decision_lock.json']=json_bytes(dict(decisions_sha256=digest(out['decisions.json']),weights=weight_hashes,
            observations_sha256=digest(data['observed.npz']),ids=ids,sealed_utc=time.time()))
    write_tar(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['fit','score']);p.add_argument('--device',default='cpu')
    a=p.parse_args();main(a.role,a.device)
