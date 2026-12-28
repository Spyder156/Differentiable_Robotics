"""Collect coherent native teacher actions on matched teacher and off-policy visits."""
from collections import deque
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
import torch
from register import sha,write

def imgsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def packet(path,**data):
    temp=path.with_suffix('.part')
    with temp.open('wb')as f:np.savez_compressed(f,**data)
    temp.replace(path)
def key(c):return f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}"

class Sensors:
    def __init__(self,root,cold,assets,teacher=False):
        sys.path[:0]=[str(cold/'code'),str(root/'teacher')]
        from native import Vision,load_actor,Online
        from sim_client import Sim
        self.assets=assets;self.root=root;self.cold=cold;self.v=Vision(assets);self.Online=Online;self.load_actor=load_actor;self.Sim=Sim
        if teacher:
            from native_anchor import AnchorAssets
            from teacher_policy import Actor
            from straight_runtime import VisualStream
            self.d=AnchorAssets(assets);self.stream=VisualStream(root/'teacher/predictive.pt',root/'teacher/projections.npz')
            self.t=Actor().cuda().eval();self.t.load_state_dict(torch.load(root/'teacher/predictive_11.pt',map_location='cuda',weights_only=True))
    def reset_teacher(self):self.codes=deque(maxlen=6)
    def student_z(self,img):return self.v([img])[0]
    def plan(self,ob,prev,tid):
        raw=self.d.vision_batch([ob['img']]);v=self.stream.from_raw(raw).half().float();q=torch.as_tensor(ob['state'],device='cuda');a=torch.as_tensor(prev,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            code=self.t.observe(v[:,None],q[None,None],a[None,None],self.v.text[tid:tid+1])[0,0].float();self.codes.append(code)
            h=list(self.codes);history=torch.stack([h[0]]*(6-len(h))+h)[None]
            seq=self.t.plan(history)[0]
        return self.t.native(seq.float())[0].cpu().numpy()
    def net(self,seed=11):return self.load_actor(self.cold,'full','coverage',seed,self.v.text.size(-1))
    def sim(self,port):return self.Sim(port=port,server=str(self.cold/'code/sim_server.py'),log=str(self.root/'logs'/f'sim{port}.log'))

@torch.inference_mode()
def collect(root,cold,assets,port):
    ban=Sensors(root,cold,assets,True);net=ban.net();spec=json.loads((root/'protocol.json').read_text());env=ban.sim(port)
    try:
        for case in spec['source']:
            expected=None
            for arm in ('expert','mixed'):
                folder=root/case['split'];folder.mkdir(exist_ok=True);path=folder/(key(case)+'_'+arm+'.npz')
                if path.exists():
                    with np.load(path)as d:st=d['start'].tolist()
                    if expected is None:expected=st
                    else:assert st==expected
                    continue
                ob=env.fresh_reset(case['suite'],case['task'],case['init']);tid=ban.v.ids[ban.v.clean(ob['task'])];start=[env.fingerprint(),imgsha(ob['img']),imgsha(ob['wrist']),imgsha(ob['state'])]
                if expected is None:expected=start
                else:assert start==expected
                online=ban.Online(net,ban.v.text[tid],'fixed');ban.reset_teacher()
                prev=np.zeros(7,'f');plan=None;age=0;before=False;off=16+5*(case['init']%3)
                rec={s:[]for s in ['z','q','previous','applied','fresh','is_teacher','takeover','rgb','rgb_tick','teacher_call','cold_proposal']};end=False
                for t in range(ob['max_steps']):
                    z=ban.student_z(ob['img']);fresh=ban.plan(ob,prev,tid)
                    online.cmd=torch.as_tensor(prev,device='cuda')[None];student,_=online.step(z,ob['state'],t)
                    teacher=arm=='expert' or not(off<=t%72<off+16)
                    takeover=t>0 and teacher and not before
                    call=teacher and (plan is None or age>=10 or takeover)
                    if call:plan=fresh;age=0
                    act=plan[age].copy() if teacher else student.copy()
                    if teacher:age+=1
                    vals=[z.cpu().half().numpy(),ob['state'].copy(),prev.copy(),act,fresh,teacher,takeover]
                    for name,v in zip(['z','q','previous','applied','fresh','is_teacher','takeover'],vals):rec[name].append(v)
                    rec['teacher_call'].append(call);rec['cold_proposal'].append(student)
                    if t%8==0:rec['rgb'].append(ob['img'][::2,::2].copy());rec['rgb_tick'].append(t)
                    res=env.step(act);ob.update(res);prev=act;before=teacher;end=res['success']
                    if res['done']:break
                rec['rgb'].append(ob['img'][::2,::2].copy());rec['rgb_tick'].append(t+1)
                packet(path,**rec,task_id=tid,start=start,end=env.fingerprint(),success=bool(end),suite=case['suite'],task=case['task'],init=case['init'],terminal_q=ob['state'])
                print(path.name,t+1,bool(end),int(sum(rec['takeover'])),flush=True)
    finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);p.add_argument('assets',type=Path);p.add_argument('--port',type=int,default=22410);args=p.parse_args();collect(args.root,args.cold,args.assets,args.port)
