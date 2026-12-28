"""Native every-tick opposed route capture, integrity checks and binary streaming."""
from pathlib import Path
import argparse,hashlib,io,json,struct,sys
import numpy as np
from PIL import Image
from protocol import PHASE,LENGTH,NAMES,sha

def rgb(frame):return np.asarray(Image.fromarray(frame).resize((96,96),Image.Resampling.BILINEAR))
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def start(env,r):
    ob=env.fresh_reset(r['suite'],r['task'],r['init']);assert r['init']<ob['n_init'];initial=env.fingerprint()
    for d in r['warm']:
        for _ in range(3):o=env.step([*d,0,0,0,-1])
    for _ in range(8):o=env.step([0,0,0,0,0,0,-1])
    return o,[initial,env.fingerprint(),digest(o['img']),digest(o['wrist']),digest(o['state'])]

def desired(r,rev):
    a,b=np.asarray(r['a']),np.asarray(r['b']);zero=np.zeros(3)
    ab=a+b if r['family']=='loop' else zero
    corners=[zero,a,ab,b,zero]
    grip=[False,r['jaw_corner']==0,False,r['jaw_corner']==1,False]
    if rev:corners=list(reversed(corners));grip=list(reversed(grip))
    result=[];finger=[]
    for i in range(4):
        for s in range(1,PHASE+1):
            t=s/PHASE;t=t*t*(3-2*t)
            result.append(corners[i]*(1-t)+corners[i+1]*t);finger.append(grip[i+1])
    for _ in range(LENGTH-4*PHASE):result.append(zero);finger.append(False)
    return np.stack(result),np.array(finger)

def teacher(r,rev,offset,q,t):
    goals,jaw=desired(r,rev);cmd=np.zeros(7,'f');cmd[:3]=np.clip(56*(offset+goals[t]-q[:3]),-.85,.85);cmd[6]=1 if jaw[t] else -1;return cmd

def record(env,r,order):
    o,receipt=start(env,r);home=o['state'][:3].copy();images=[rgb(o['img'])];states=[o['state']];acts=[];flags=[]
    for tick in range(LENGTH):
        a=teacher(r,order,home,o['state'],tick);o=env.step(a);states.append(o['state']);images.append(rgb(o['img']));acts.append(a);flags.append(o['done'])
    return dict(rgb=np.stack(images),q=np.stack(states),a=np.stack(acts),done=flags,start=receipt,end=env.fingerprint())

def send(key,data):
    b=io.BytesIO();np.savez_compressed(b,**data);blob=b.getvalue();head=json.dumps(dict(key=key,n=len(blob),sha=hashlib.sha256(blob).hexdigest())).encode();out=sys.stdout.buffer;out.write(struct.pack('!I',len(head)));out.write(head);out.write(blob);out.flush()

def receive(root):
    root.mkdir(parents=True,exist_ok=True);inp=sys.stdin.buffer
    while head:=inp.read(4):
        if len(head)!=4:raise EOFError('truncated group')
        header=json.loads(inp.read(struct.unpack('!I',head)[0]));blob=inp.read(header['n'])
        if hashlib.sha256(blob).hexdigest()!=header['sha']:raise IOError('bad native packet')
        p=root/(header['key']+'.npz')
        if p.exists() and p.read_bytes()!=blob:raise IOError('global replay differs '+str(p))
        tmp=p.with_suffix('.part');tmp.write_bytes(blob);tmp.replace(p);print(header['key'],len(blob),flush=True)

def capture(args):
    from sim_client import Sim
    root=args.root;spec=json.loads((root/'protocol.json').read_text());env=Sim(port=args.port,server=args.server,log=str(root/f'sim_{args.port}.log'))
    try:
        cases=[r for r in spec['cases']if r['split'] in ('train','validation')] if args.mode=='source' else [r for r in spec['cases']if r['split']=='test']
        for ix,r in enumerate(cases):
            if ix%2!=args.shard or r['key'] in args.skip.split(','):continue
            paths=[record(env,r,k)for k in range(2)];assert paths[0]['start']==paths[1]['start'] and np.array_equal(paths[0]['rgb'][0],paths[1]['rgb'][0])
            send(r['key'],{k:np.asarray([p[k]for p in paths])for k in paths[0]})
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','goals','receive']);p.add_argument('root',type=Path);p.add_argument('--server');p.add_argument('--port',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');args=p.parse_args();(receive(args.root) if args.mode=='receive' else capture(args))
