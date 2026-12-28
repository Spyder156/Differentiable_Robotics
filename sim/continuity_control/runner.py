"""Execute identical ACT weights from a true reset under each causal camera filter."""
from collections import deque
from pathlib import Path
import argparse,hashlib,io,json,os,struct,sys,time
import numpy as np
import torch
from protocol import FILTERS,MOTORS,checksum
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def key(c):return f"{c['suite']}_t{c['task']:02}_i{c['init']:02}_s{c['seed']}"
def emit(name,z):
    b=io.BytesIO();np.savez_compressed(b,**z);blob=b.getvalue();head=json.dumps(dict(name=name,size=len(blob),sha=hashlib.sha256(blob).hexdigest())).encode();out=sys.stdout.buffer;out.write(struct.pack('!I',len(head))+head+blob);out.flush()
def receive(root):
    root.mkdir(parents=True,exist_ok=True);st=sys.stdin.buffer
    while b:=st.read(4):
        if len(b)!=4:raise EOFError('partial header')
        h=json.loads(st.read(struct.unpack('!I',b)[0]));x=st.read(h['size'])
        if hashlib.sha256(x).hexdigest()!=h['sha']:raise IOError('bad packet')
        dest=root/(h['name']+'.npz')
        if dest.is_file() and dest.read_bytes()!=x:raise IOError('duplicate changed packet')
        tmp=dest.with_suffix('.part');tmp.write_bytes(x);tmp.replace(dest);print(h['name'],len(x),flush=True)

class Motor:
    def __init__(self,root,assets):
        sys.path.insert(0,str(root/'inputs'))
        from native_anchor import AnchorAssets
        from straight_runtime import VisualStream
        from policy import Actor
        self.assets=AnchorAssets(assets);self.cells=VisualStream(None,root/'inputs/projections.npz')
        with np.load(assets/'text_clip.npz')as f:
            pooled=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.lang=torch.tensor(pooled,dtype=torch.float32,device='cuda');self.actors={}
        for seed in (11,22):
            for name,prefix in [('raw','dino'),('smooth','ema')]:
                act=Actor().eval().cuda();p=root/'inputs'/f'{prefix}_{seed}.pt';receipt=json.loads(p.with_suffix('.json').read_text());assert receipt['weight']==checksum(p)
                act.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'));self.actors[seed,name]=act
    def feature(self,img,cache):
        k=digest(img)
        if k not in cache:cache[k]=self.cells.from_raw(self.assets.vision_batch([img])).half().float()
        return cache[k]
    def command(self,net,z,q,prev,task,hist,t):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            code=net.observe(z[:,None],torch.as_tensor(q,device='cuda')[None,None],torch.as_tensor(prev,device='cuda')[None,None],self.lang[task:task+1])[0,0].float()
            hist.append(code)
            if t%10:return None
            h=list(hist);seq=net.plan(torch.stack([h[0]]*(6-len(h))+h)[None])[0]
        return net.native(seq.float())[0].cpu().numpy()

@torch.inference_mode()
def run(args):
    root=args.root;d=json.loads((root/'design.json').read_text())
    assert all(checksum(root/p)==h for p,h in d['files'].items());sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    all_cases=d['cases']
    if args.sentinel:all_cases=[dict(suite='spatial',task=0,init=9,seed=11)]
    cases=[c for i,c in enumerate(all_cases)if i%args.lanes==args.lane]
    skip=set(args.skip.split(','));motor=Motor(root,args.assets);env=Sim(port=args.port,server=str(root/'code/contact_server.py'),log=str(root/f'sim_{args.port}.log'))
    try:
        for c in cases:
            cache={};anchor=None;actor_seed=c['seed'];taskkey=key(c)
            for mt in MOTORS:
                for fl in (('raw',)if mt=='raw' else ('ema',)) if args.sentinel else FILTERS:
                    label=taskkey+'_'+mt+'_'+fl
                    if label in skip:continue
                    obs=env.fresh_reset(c['suite'],c['task'],c['init']);tid=motor.assets.task_id(obs['task'])
                    audit=[env.fingerprint(),digest(obs['img']),digest(obs['wrist']),digest(obs['state'])]
                    if anchor is None:anchor=audit
                    assert anchor==audit
                    net=motor.actors[actor_seed,mt];qhist=deque(maxlen=6);delay=deque(maxlen=4);prev=np.zeros(7,'f');ema=last=None;close_at=touch_at=-1;last_prev=-1.;previous_delta=None
                    trace={n:[]for n in ['q','a','pulse','touch','left','right','height','rgb','frames','speed','turn','residual','img','qhash','contact_names']};mask=[]
                    for t in range(obs['max_steps']):
                        tactile=obs['tactile_audit'];raw=motor.feature(obs['img'],cache);delay.append(raw);ema=raw if ema is None else .25*raw+.75*ema
                        if touch_at<0 and tactile['touch']:touch_at=t
                        if close_at<0 and t>0 and prev[6]>0 and last_prev<=0:close_at=t
                        event=touch_at if fl.startswith('touch') else close_at if fl.startswith('close') else -1;begin=event+(20 if fl.endswith('late') else 0)
                        hit=event>=0 and begin<=t<begin+16
                        x=raw if fl=='raw' or hit else delay[0] if fl=='delay3' else ema
                        delivered=x.half().float();delta=None if last is None else (delivered-last).flatten()
                        if delta is not None and previous_delta is not None:
                            turn=float(torch.nn.functional.cosine_similarity(delta,previous_delta,dim=0).clamp(-1,1).acos().rad2deg())if min(float(delta.norm()),float(previous_delta.norm()))>1e-7 else np.nan
                        else:turn=np.nan
                        prop=motor.command(net,delivered,obs['state'],prev,tid,qhist,t)
                        if prop is not None:plan=prop
                        a=plan[t%10].copy();trace['a'].append(a);trace['q'].append(obs['state'].copy());trace['qhash'].append(digest(obs['state']));trace['pulse'].append(hit);trace['img'].append(digest(obs['img']))
                        for n in ['touch','left','right','height']:trace[n].append(tactile[n])
                        trace['contact_names'].append('|'.join(sorted(set(x[1]for x in tactile['pairs']))));trace['speed'].append(float(delta.norm()) if delta is not None else np.nan);trace['turn'].append(turn);trace['residual'].append(float((delivered-raw).norm()))
                        if t%8==0:trace['rgb'].append(obs['img'][::2,::2].copy());trace['frames'].append(t)
                        last=delivered;previous_delta=delta;last_prev=prev[6];prev=a;res=env.step(a);obs.update(res)
                        if res['done']:break
                    trace['frames'].append(t+1);trace['rgb'].append(obs['img'][::2,::2].copy());final=obs['tactile_audit']
                    emit(label,dict(**trace,suite=c['suite'],task=c['task'],init=c['init'],seed=actor_seed,motor=mt,visual_filter=fl,success=bool(obs['success']),steps=t+1,start=audit,end=env.fingerprint(),end_q=obs['state'],end_img=digest(obs['img']),terminal_touch=final['touch'],terminal_height=final['height'],close_at=close_at,touch_at=touch_at,design=checksum(root/'design.json')))
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','receive']);p.add_argument('root',type=Path);p.add_argument('--assets',type=Path,default=Path('/workspace/aktok'));p.add_argument('--port',type=int,default=22514);p.add_argument('--lanes',type=int,default=2);p.add_argument('--lane',type=int,default=0);p.add_argument('--skip',default='');p.add_argument('--sentinel',action='store_true');a=p.parse_args();(receive(a.root)if a.mode=='receive'else run(a))
