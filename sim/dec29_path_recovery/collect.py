"""Measure every alternative from a byte-verified physical prefix; stream public and hidden records separately."""
import argparse,hashlib,io,json,os,struct,sys
from pathlib import Path
import numpy as np
def emit(key,kind,**data):
    buf=io.BytesIO();np.savez_compressed(buf,**data);payload=buf.getvalue();hh=hashlib.sha256(payload).hexdigest()
    header=json.dumps([key,kind,len(payload),hh]).encode();f=CHANNEL;f.write(struct.pack('!I',len(header)));f.write(header);f.write(payload);f.flush()
def collect(args):
    global CHANNEL
    CHANNEL=os.fdopen(os.dup(1),'wb');os.dup2(2,1);sys.stdout=sys.stderr
    sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
    import native
    from generate import snapshot,branch
    from timing import advance,history
    stages=[1,3,5,8];plan=json.loads(args.file.read_text());seen=set(args.skip.split(','));env=None;task=None
    class Layout(native.MugTask):
        def reset(self,init):
            super().reset(init)
            for name,offset in zip((native.MUG,native.PLATE),np.array(self.row['layout']).reshape(2,2)):
                j=self.objects[name].joints[0];q=self.sim.data.get_joint_qpos(j).copy();q[:2]+=offset;self.sim.data.set_joint_qpos(j,q)
            self.sim.forward();self.env._update_observables(force=True);self.obs=self.env.env._get_observations()
            for _ in range(6):self.step(np.array([0,0,0,0,0,0,-1.]))
            self.mug0=self.body_pose(native.MUG)[0];self.nominal=self.grasp_target();self.plate=self.body_pose(native.PLATE)[0];self.z0=self.mug0[2]
    try:
        for row in plan['cases']:
            key=row['key']
            if key in seen:continue
            if task!=row['task']:
                if env is not None:env.env.close()
                task=row['task'];native.TASK=task;env=Layout()
            env.row=row
            def prefix():
                env.prefix(row['init'],np.array(row['offset']),lift_steps=0);env.record=True
            prefix();hist={};finger=[]
            for t in range(1,9):
                advance(env)
                if t in stages:
                    rgb,q,prev,h=history(env);hist[t]=(rgb.copy(),q.copy(),prev.copy());finger.append(h)
            flat=[np.concatenate([hist[1][j],hist[3][j][-2:],hist[5][j][-2:],hist[8][j][-3:]]) for j in range(3)]
            for t,ix in zip(stages,[31,33,35,38]):
                for j in range(3):assert np.array_equal(hist[t][j],flat[j][ix-31:ix+1])
            emit(key,'observations',rgb=flat[0],q=flat[1],prev=flat[2].astype('float32'),native_hashes=finger)
            env.record=False;ok,fr,n=branch(env,False)
            pay=[int(ok)];photos=[fr[::3]];steps=[n+8]
            for j,t in enumerate(stages):
                prefix()
                for _ in range(t):advance(env)
                if history(env)[-1]!=finger[j]:raise RuntimeError('Incorrect physical replay '+key+' '+str(t))
                env.record=False;ok,fr,n=branch(env,True);pay.append(int(ok));photos.append(fr[::3]);steps.append(n+t)
            emit(key,'outcomes',pay=np.array(pay),frames=np.stack(photos),steps=steps,native_hashes=finger)
    finally:
        if env is not None:env.env.close()
def receive(out):
    p=sys.stdin.buffer
    while b:=p.read(4):
        length=struct.unpack('!I',b)[0]
        if length>65536:raise ValueError('Unexpected native stream header')
        key,kind,n,hh=json.loads(p.read(length));data=p.read(n)
        if hashlib.sha256(data).hexdigest()!=hh:raise ValueError('Incomplete record '+key)
        dest=out/kind/(key+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==hh
        else:
            t=dest.with_suffix('.part');t.write_bytes(data);t.replace(dest)
        if kind=='outcomes':print(key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['collect','receive']);p.add_argument('file',type=Path);p.add_argument('--skip',default='');a=p.parse_args()
    if a.mode=='collect':collect(a)
    else:receive(a.file)

