"""Native-return fitting with immutable turn magnitude, a common frozen motor and an origin-matched null."""
import hashlib,io,json,struct,sys
import numpy as np
import torch
from curvature import CurvatureActor
from model import PixelActor,HISTORY
from learning import Dataset,STEPS,grad_diagnostic,kl_exact,metrics,paramscope,rank
from calibrate import calibrate,encode


class AngleObserver(CurvatureActor):
    def __init__(self):
        super().__init__('magnitude');self.register_buffer('origin',torch.zeros(()))
    def logit(self,h,anchor,stage,plan):return super().logit(h,anchor,stage,plan)-self.origin


def train(data,base,seed,initial,plans,tapes):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=AngleObserver().cuda().eval();m.load_state_dict(base,strict=False);m.origin.copy_(initial)
    groups={k:[]for k in ('clock','image','mixer')}
    for n,p in m.named_parameters():
        k=paramscope(n);p.requires_grad_(k in groups)
        if k in groups:groups[k].append(p)
    lr={'clock':4e-4,'image':2.5e-5,'mixer':6e-5};opt=torch.optim.AdamW([{'params':v,'lr':lr[k]}for k,v in sorted(groups.items())],weight_decay=0)
    fit,valid=data.fit,data.valid;y=data.y[:,:2];ref=data.predict(m,np.arange(len(data.ids)))[0];nonzero=fit[(y[fit,0]!=y[fit,1]).cpu().numpy()]
    ix=np.array(list(nonzero[:12])+list(np.setdiff1d(fit,nonzero)[:max(1,12-min(12,len(nonzero)))]),int)
    diag=grad_diagnostic(m,data,ix,y);schedule=hashlib.sha256();best=(-1.,-1);selected=None;history=[]
    for step in range(241):
        if step in STEPS:
            a,_,_=data.predict(m,fit);b,_,_=data.predict(m,valid);sf=metrics(a,y[fit]);sv=metrics(b,y[valid]);history.append(dict(step=step,fit=sf,validation=sv));key=(sv['expected'],-step)
            if key>best:best=key;selected={k:v.detach().cpu().clone()for k,v in m.state_dict().items()}
        if step==240:break
        ix=rng.choice(fit,size=24,replace=True);schedule.update(ix.astype('<i8').tobytes());v,_,_=data.forward(m,ix)
        delta=y[ix,0]-y[ix,1];loss=-(delta*v.sigmoid()).mean()+.04*kl_exact(v,ref[ix]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_((p for p in m.parameters()if p.requires_grad),2.);opt.step()
    m.load_state_dict(selected);rate=calibrate(m,tapes,plans);v,hs,_=data.predict(m,valid)
    return m,dict(seed=seed,selected=-best[1],history=history,gradient=diag,rate=rate,origin=float(initial),fit=len(fit),validation=len(valid),fit_nonconstant=len(nonzero),schedule=schedule.hexdigest(),selected_rank=rank(hs),selected_score_change=float((v-ref[valid]).abs().mean()))


def payload():
    import tarfile
    n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];assert 0<n<750_000_000
    with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read(n)),mode='r:')as t:return {e.name:t.extractfile(e).read()for e in t}


def send(name,raw):
    digest=hashlib.sha256(raw).hexdigest();out=sys.stdout.buffer;out.write((json.dumps(dict(name=name,sha=digest,size=len(raw)))+'\n').encode());out.write(raw);out.flush();assert sys.stdin.buffer.readline().strip().decode()==digest;return digest


def arrays(raw):
    with np.load(io.BytesIO(raw)) as data:return dict(data)


def save(m,name,meta):
    s=io.BytesIO();torch.save(dict(mode='magnitude',state={k:v.cpu()for k,v in m.state_dict().items()},kind='terminal_angle'),s);meta['weights']=send(name+'.pt',s.getvalue());send(name+'.json',json.dumps(meta,allow_nan=False).encode())


def main(action):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');raw=payload();base=torch.load(io.BytesIO(raw['fixed.pt']),weights_only=True)['state']
    if action=='fit':
        data=Dataset(arrays(raw['sensor.npz']),arrays(raw['rewards.npz']));initial=AngleObserver().cuda().eval();initial.load_state_dict(base,strict=False)
        center=data.predict(initial,data.fit)[0].median();initial.origin.copy_(center)
        motor=PixelActor('fixed').cuda().eval();motor.load_state_dict(base);tapes=[arrays(v)for k,v in sorted(raw.items())if k.startswith('rates/')]
        with torch.inference_mode():plans=[motor.native(motor.forecasts(encode(motor,t)[:,-1]))for t in tapes]
        rate=calibrate(initial,tapes,plans);save(initial,'intact',dict(gradient_blocked=True,rate=rate,origin=float(center)))
        for seed in (11,22,33):
            m,meta=train(data,base,seed,center,plans,tapes);save(m,f'angle_{seed}',meta)
        return
    sens=arrays(raw['sensor.npz']);rows=[dict(id=str(i),utilities={},choices={})for i in sens['id']]
    for tag in ('intact','angle_11','angle_22','angle_33'):
        m=AngleObserver().cuda().eval();m.load_state_dict(torch.load(io.BytesIO(raw[tag+'.pt']),weights_only=True)['state'])
        with torch.inference_mode():
            for first in range(0,len(rows),24):
                sl=slice(first,first+24);x=[torch.from_numpy(sens[k][sl]).cuda()for k in ('front','wrist','sensor_q','sensor_prev','language','held','age')];scores=m.scores(tuple(x[:5]),x[5],x[6]).cpu().tolist()
                for i,s in enumerate(scores,first):
                    rows[i]['utilities'][tag]=s;rows[i]['choices'][tag]=dict(zero=s>0,rate=s>float(m.threshold));rows[i].setdefault('thresholds',{})[tag]=float(m.threshold)
    for r in rows:
        s=float(np.mean([r['utilities']['angle_'+str(n)] for n in (11,22,33)]));v=np.mean([r['utilities']['angle_'+str(n)]-r['thresholds']['angle_'+str(n)]for n in (11,22,33)])
        r['utilities']['angle_mean']=s;r['choices']['angle_mean']=dict(zero=s>0,rate=bool(v>0))
    send('decisions.json',json.dumps(dict(rows=rows),allow_nan=False,indent=2).encode())

if __name__=='__main__':main(sys.argv[1])
