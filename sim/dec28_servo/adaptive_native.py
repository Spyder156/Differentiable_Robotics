"""Native evaluation under two actuators with hidden gains, using strictly visual feedback."""
import argparse,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
import native
from adaptive import Adaptive,nearby
from adaptive_register import ARMS
from control import Forward
from covariance_fit import kalman
from protocol import sha


ALL=(*ARMS,'local_conditional','local_permuted_conditional')


class Conditional(Adaptive):
    def __init__(self,root):
        super().__init__(root)
        with np.load(root/'posterior.npz') as f:self.params={s:(f[s+'_cov'],float(f[s+'_noise'])) for s in ('paired','permuted')}

    def select(self,arm,current,goal,remaining,previous):
        if arm not in ALL[-2:]:return super().select(arm,current,goal,remaining,previous)
        z=current['raw'];zg=goal['raw'];kind='paired' if arm=='local_conditional' else 'permuted';cov,noise=self.params[kind]
        if remaining==4:self.cov=cov.copy();self.mean=np.zeros(98,'f');self.last=None
        norms=None
        if self.last is not None:
            old,pred,uncorrected,index=self.last;delta=(z-old)@self.rt;res=delta-pred
            norms=[float(np.linalg.norm(res)),float(np.linalg.norm(delta-uncorrected)),float(np.linalg.norm(delta))]
            K=kalman(self.cov,index,noise).astype('f');self.mean+=K@res
            self.cov-=K@self.cov[index*7:index*7+7,:];self.cov=(self.cov+self.cov.T)*.5
        neighbors=nearby(z,self.starts,self.sd,self.k);base=self.effects[neighbors].mean(0);effects=base+self.mean.reshape(7,2,7)
        act=Forward(np.zeros(0,'f'),effects,0.).plan((zg-z)@self.rt,remaining,previous).tolist();a=act[0];phase=int(a==previous)
        self.trace.append(dict(arm=arm,remaining=remaining,chosen=a,measured_prediction_errors=norms,adjustment_norm=float(np.linalg.norm(self.mean))))
        self.last=(z.copy(),effects[a,phase].copy(),base[a,phase].copy(),2*a+phase);return act


def run(args):
    from sim_client import Sim
    root=args.root;lock=json.loads((root/'launch.json').read_text());parent=root.parent
    for p,d in lock['files'].items():assert sha(root/p)==d, p
    spec=json.loads((root/'protocol.json').read_text());assert sha(root/'prefix_commands.npz')==spec['prefixes_sha']
    assert sha(parent/'launch.json')==spec['primary_sha']
    vision=native.Vision(parent,args.dino);engine=Conditional(root);sim=Sim(port=args.port,server=str(parent/'server.py'),log=str(root/f'sim_{args.port}.log'))
    unchanged=native.advance;native.ARMS=ALL;skip=set(args.skip.split(','))
    try:
        with np.load(root/'prefix_commands.npz') as pre:
            for j,row in enumerate(spec['cases']):
                # Keep both actuator conditions for a physical start on the same lane and alternate suite/start work.
                if (j//2)%args.shards!=args.shard or row['key'] in skip:continue
                def apply(simulator,actions):
                    a=np.array(actions,dtype=np.float32,copy=True)
                    # Warm-up history always has at least twenty native actions; all interventions are four ticks long.
                    if row['plant']=='anisotropic' and len(a)==4:a[:,:3]*=np.array([1.65,.55,1.25],dtype='f')
                    return unchanged(simulator,a)
                native.advance=apply;print(row['key'],'begin',file=sys.stderr,flush=True)
                for attempt in range(2):
                    engine.trace=[]
                    try:
                        blob=native.measure(sim,engine,vision,row,pre[row['key']]);break
                    except ValueError as e:
                        native.send(str(e).encode(),dict(key=row['key'],type='mismatch',attempt=attempt));blob=None
                if blob is not None:
                    buf=io.BytesIO(blob)
                    with zipfile.ZipFile(buf,'a',compression=zipfile.ZIP_DEFLATED) as zf:
                        t=io.BytesIO();np.save(t,np.array(json.dumps(engine.trace)));zf.writestr('trace_json.npy',t.getvalue())
                    native.send(buf.getvalue(),dict(key=row['key'],type='native',attempt=attempt,lock=sha(root/'launch.json')))
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','receive']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path)
    p.add_argument('--port',type=int,default=21988);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2);p.add_argument('--skip',default='');a=p.parse_args();torch.set_num_threads(1)
    if a.mode=='run':run(a)
    else:native.receive(a.root)
