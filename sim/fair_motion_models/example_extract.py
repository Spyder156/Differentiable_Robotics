"""Export actual two-view cell maps and independent source PCA coordinates for synchronized replay."""
import gc,hashlib,io,json,sys,zipfile
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from contact_extract import Encoder,read_packet,write_packet
from pixels import DESIGN,location
from model import PixelPolicy,HISTORY,resize_rgb
from bank import LANG


def key(prefix,r):return hashlib.sha256((prefix+str(r['id'])).encode()).hexdigest()


def case(row,window=None):
    tab=pq.read_table(location(row),columns=['image','wrist_image','state','actions','frame_index'],use_threads=False).to_pydict();n=len(tab['image']);assert tab['frame_index']==list(range(n))
    a=np.array(tab['actions'],'f');prev=np.r_[a[:1]*0,a[:-1]];q=np.array(tab['state'],'f');sl=np.arange(n)if window is None else np.arange(window,window+20)
    rgb=[]
    for t in sl:
        pair=[]
        for name in ('image','wrist_image'):
            with Image.open(io.BytesIO(tab[name][t]['bytes']))as im:pair.append(np.asarray(im.convert('RGB')).copy())
        rgb.append(pair)
    return dict(row=row,q=q[sl],a=a[sl],prev=prev[sl],rgb=np.asarray(rgb),ticks=sl)


def pca(x):
    x=np.asarray(x,'f');mu=x.mean(0);u=torch.from_numpy(x-mu).cuda().double()
    if u.shape[0]<u.shape[1]:
        s,e=torch.linalg.eigh(u@u.T);basis=(u.T@e[:,-3:].flip(1))/s[-3:].clamp_min(1e-10).flip(0).sqrt()
    else:s,e=torch.linalg.eigh(u.T@u);basis=e[:,-3:].flip(1)
    basis=basis.float().cpu().numpy();sgn=np.sign(basis[np.abs(basis).argmax(0),np.arange(3)]);basis*=sgn
    var=(s[-3:].flip(0)/s.clamp_min(0).sum()).cpu().numpy();return mu,basis,var


def coords(src,ref):
    mean,b,v=ref;arr=np.asarray(src,'f');z=(arr-mean)@b;d=arr[1:]-arr[:-1];mag=np.linalg.norm(d,axis=1);prod=mag[1:]*mag[:-1];ang=np.arccos(np.clip((d[1:]*d[:-1]).sum(1)/np.maximum(prod,1e-9),-1,1))*180/np.pi
    turns=[None,None]+[round(float(k),2)if p>1e-9 else None for k,p in zip(ang,prod)];c=arr-arr.mean(0);lam=np.linalg.eigvalsh(c@c.T).clip(0);prob=lam/max(float(lam.sum()),1e-12);rank=np.exp(-(prob*np.log(np.maximum(prob,1e-12))).sum())
    return dict(xyz=z.round(4).tolist(),explained=np.asarray(v).round(5).tolist(),within_episode_effective_rank=float(rank),bend=turns,speed=[None]+mag.round(4).tolist())


def stream(probe,x):
    cls=[];patch=[]
    for j in range(0,len(x),12):
        both=x[j:j+12].reshape(-1,*x.shape[-3:]);c,p=probe.parts(both)
        cls.append(c.float().cpu().numpy().reshape(-1,2,c.shape[-1]));patch.append(p.float().cpu().numpy().reshape(-1,2,16,p.shape[-1]))
    return np.concatenate(cls),np.concatenate(patch)


def flat(c,p,v):return np.concatenate((c[:,v],p[:,v].reshape(len(c),-1)),1)


def ema(x):
    out=x.copy()
    for t in range(1,len(x)):out[t]=.75*out[t-1]+.25*x[t]
    return out


def stages(probe,source,examples,out,name):
    sample=[]
    for c in source:sample.append(stream(probe,c['rgb'][::3]))
    cs=np.concatenate([s[0]for s in sample]);ps=np.concatenate([s[1]for s in sample]);del sample
    refs=[]
    for v in range(2):
        r=pca(flat(cs,ps,v));cp=pca(ps[:,v].reshape(-1,ps.shape[-1]));proj=(ps[:,v]-cp[0])@cp[1];lo,hi=np.percentile(proj.reshape(-1,3),[3,97],axis=0);refs.append((r,cp,lo,hi))
    for c,result in zip(examples,out):
        cc,pp=stream(probe,c['rgb'])
        for k,sc,sp in [(name,cc,pp)]+([('ema',ema(cc),ema(pp))]if name=='dino'else[]):
            views={}
            for v,view in enumerate(('exterior','wrist')):
                r,cp,lo,hi=refs[v];d=coords(flat(sc,sp,v),r);s=(sp[:,v]-cp[0])@cp[1];d['maps']=(255*np.clip((s-lo)/(hi-lo).clip(1e-6),0,1)).astype('uint8').tolist();views[view]=d
            result['stages'][k]=views


class ActorCamera:
    def __init__(self,m):self.m=m
    def parts(self,rgb):
        images=torch.from_numpy(np.stack([resize_rgb(im)for im in rgb])).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):x=self.m.camera(images).float()
        return x[:,:1],x[:,1:]


def states(policy,c,text):
    f=[];w=[];m=policy.model;mem=[];policy.reset();plans=[];cuts=[];util=[];age=[];applied=[]
    for j in range(0,len(c['q']),24):
        xx=c['rgb'][j:j+24];both=[torch.from_numpy(np.stack([resize_rgb(v)for v in xx[:,k]])).cuda()for k in range(2)];a,b=m.frame_tokens(*both);f.append(a);w.append(b)
    f,w=torch.cat(f),torch.cat(w);language=text[c['row']['task']]
    for j in range(len(f)):
        a,info=policy.step_tokens(f[j],w[j],c['q'][j],c['prev'][j],language,j);mem.append(info['state']);age.append(info['pre_age']);util.append(info['utility']);applied.append(a)
        if info['start']:cuts.append(j);plans.append(np.round(info['plan'],4).tolist())
    return np.asarray(mem),dict(cuts=cuts,query_plans=plans,score=util,pre_age=age,commands=np.round(applied,4).tolist(),threshold=float(m.threshold))


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(read_packet());spec=json.loads(DESIGN.read_text())['splits'];sr=spec['train'];selected=[min((v for v in sr if v['task']==t),key=lambda r:key('visual-source-v1/',r))for t in sorted({v['task']for v in sr})]
    source=[]
    for r in selected:
        n=pq.ParquetFile(location(r)).metadata.num_rows;start=3+int(key('visual-control-v1/',r)[:9],16)%max(1,n-23);source.append(case(r,start))
    held=min((r for r in spec['unseen']if r['task']==0),key=lambda r:key('fair-motion-demo-v1/',r));examples=[case(spec['validation'][0]),case(held)]
    with np.load(LANG)as f:text=torch.from_numpy(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('f')).cuda();sent=f['sentences'].tolist()
    out=[dict(episode=c['row']['id'],task=c['row']['task'],instruction=sent[c['row']['task']],group=name,ticks=len(c['q']),q=np.round(c['q'],4).tolist(),expert=c['a'].round(4).tolist(),stages={},policies={})for c,name in zip(examples,('Familiar calibration demonstration','Excluded long-horizon demonstration'))]
    for n,tag in [('released_dino','dino'),('released_v1c','v1c')]:
        m=Encoder(n);stages(m,source,examples,out,tag);del m;gc.collect();torch.cuda.empty_cache()
    for mode in ('turn','direct','fixed','conventional'):
        blob=read_packet();assert hashlib.sha256(blob).hexdigest()==cfg['weights'][mode];p=PixelPolicy.load(io.BytesIO(blob));del blob
        if mode=='turn':
            stages(ActorCamera(p.model),source,examples,out,'trained');htrain=np.concatenate([states(p,c,text)[0][7:]for c in source]);mixed=pca(htrain)
        for c,r in zip(examples,out):
            mem,policy=states(p,c,text);r['policies'][mode]=policy
            if mode=='turn':r['mixed']=coords(mem,mixed)
        del p;gc.collect();torch.cuda.empty_cache()
    result=dict(source_examples=[dict(id=c['row']['id'],task=c['row']['task'],first=int(c['ticks'][0]),last=int(c['ticks'][-1]))for c in source],examples=out,weights=cfg['weights']);zipbuf=io.BytesIO()
    with zipfile.ZipFile(zipbuf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as ar:
        ar.writestr('examples.json',json.dumps(result,separators=(',',':'),allow_nan=False))
        for c in examples:
            for t,pair in enumerate(c['rgb']):
                for vi,im in enumerate(pair):
                    b=io.BytesIO();Image.fromarray(im).save(b,format='WEBP',quality=83,method=2);ar.writestr(f"media/e{c['row']['id']}/{vi}_{t:04d}.webp",b.getvalue())
    write_packet('examples.zip',zipbuf.getvalue())

if __name__=='__main__':main()
