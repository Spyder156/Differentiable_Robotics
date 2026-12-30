"""Replay immutable motor proposals on the preselected measured demonstrations."""
import hashlib,io,json,sys,struct,time
from pathlib import Path
import numpy as np
import torch
from model import HISTORY,MAX_AGE,MIN_AGE,PixelPolicy
from curvature import CurvaturePolicy
from demo_metrics import compare,origin_schedule,stable
from pixels import DESIGN,read
from bank import LANG


def packet():
    n=int.from_bytes(sys.stdin.buffer.read(8),'little');assert 0<n<460_000_000
    buf=sys.stdin.buffer.read(n);assert len(buf)==n;return buf


def send(name,blob):
    if isinstance(blob,dict):blob=json.dumps(blob,allow_nan=False).encode()
    sha=hashlib.sha256(blob).hexdigest();sys.stdout.buffer.write((json.dumps(dict(name=name,length=len(blob),sha=sha))+'\n').encode());sys.stdout.buffer.write(blob);sys.stdout.buffer.flush();assert sys.stdin.buffer.readline().strip().decode()==sha


def load_cases():
    spec=json.loads(DESIGN.read_text())['splits'];out=[]
    for split,num in [('validation',2),('unseen',4)]:
        vals=spec[split]
        for task in sorted({r['task'] for r in vals}):
            rr=sorted((r for r in vals if r['task']==task),key=lambda r:hashlib.sha256(('fair-motion-demo-v1/'+str(r['id'])).encode()).hexdigest())[:num]
            for r in rr:
                z,q,a=read(r);out.append((split,r,z,q,a))
    return out


@torch.inference_mode()
def score(m,case,lang):
    split,r,z,q,a=case;device='cuda';n=len(q);qt=torch.from_numpy(q).cuda();pt=torch.from_numpy(np.concatenate((a[:1]*0,a[:-1]))).cuda();f=[];w=[]
    for i in range(0,n,32):
        im=torch.from_numpy(z[i:i+32]).cuda();front,wrist=m.frame_tokens(im[:,0],im[:,1]);f.append(front);w.append(wrist)
    f,w=torch.cat(f),torch.cat(w);h=m.encode_tokens(f[None],w[None],qt[None],pt[None],lang[r['task']][None])[0]
    p=m.native(m.forecasts(h));continuous=p.cpu().numpy();adaptive=m.mode in ('turn','direct');table=np.zeros((n,21),'f')
    if adaptive:
        for sub in torch.arange(n,device=device).split(48):
            age=torch.arange(MIN_AGE,MAX_AGE,device=device)[None].expand(len(sub),-1);width=age.shape[1]
            hs=h[(sub[:,None]+torch.arange(1-HISTORY,1,device=device)).clamp_min(0)]
            hs=hs[:,None].expand(-1,width,-1,-1).reshape(-1,HISTORY,h.shape[-1]);pl=p[(sub[:,None]-age).clamp_min(0)].reshape(-1,20,7)
            ages=age.reshape(-1,1);v=m.logit(hs,torch.full_like(ages,HISTORY-1),ages,pl)
            table[sub.cpu().numpy()[:,None],age.cpu().numpy()]=v.reshape_as(age).cpu().numpy()
    starts=origin_schedule(table,n,float(m.threshold),adaptive)
    result=compare(a,continuous,starts,r['id']);result.update(episode=r['id'],task=r['task'],split=split)
    return result


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(packet());cases=load_cases()
    with np.load(LANG)as x:lang=torch.from_numpy(((x['tokens']*x['mask'][...,None]).sum(1)/x['mask'].sum(1)[:,None]).astype('f')).cuda()
    send('roster.json',dict(cases=[dict(split=s,episode=r['id'],task=r['task'],ticks=len(q))for s,r,_,q,_ in cases],episodes=len(cases)))
    for r in cfg:
        blob=packet();assert hashlib.sha256(blob).hexdigest()==r['sha'];cls=CurvaturePolicy if r['family']=='curvature' else PixelPolicy
        actor=cls.load(io.BytesIO(blob));rows=[score(actor.model,c,lang)for c in cases]
        send(r['name']+'.json',dict(checkpoint=r['sha'],rows=rows,threshold=float(actor.model.threshold)))

if __name__=='__main__':main()
