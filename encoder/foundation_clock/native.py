"""Deploy the source-trained stopping rule with the same released pi0.5 action generator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim


def load_heads(root):
    from fit import Head
    lock=json.loads((root/'heads/lock.json').read_text());result={}
    for mode in ('geometry','free'):
        bank=[]
        for seed in (11,22,33):
            p=root/'heads'/f'{mode}_{seed}.pt'
            if hashlib.sha256(p.read_bytes()).hexdigest()!=lock['heads'][p.name]['sha256']:raise ValueError('Head checksum changed')
            ck=torch.load(p,map_location='cuda',weights_only=True);net=Head(mode).cuda().eval();net.load_state_dict(ck['weights'])
            bank.append((net,ck['threshold']))
        result[mode]=bank
    return result


class Scheduler:
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank;self.history=[];self.second=False
    def tick(self,t,z,q,a):
        obs=(z,torch.as_tensor(q,device='cuda').float(),torch.as_tensor(a,device='cuda').float())
        self.history.append(obs);self.history=self.history[-31:]
        phase=t%16
        if phase==0:self.second=False;return True,np.nan
        if self.second or phase<6:return False,np.nan
        if phase==10:request=True;value=np.nan
        elif self.mode=='fixed8':request=phase==8;value=np.nan
        else:
            # Rebuild the encoder from the same 15-control causal history as training.
            needed=16+phase;hist=self.history[-needed:];hist=[hist[0]]*(needed-len(hist))+hist
            x=[torch.stack(v)[None] for v in zip(*hist)]
            value=float(torch.stack([net.scores(*x)[0,-1]+.55*(phase-8)-cut for net,cut in self.bank]).mean())
            request=value>=0
        if request:self.second=True
        return request,value


@torch.inference_mode()
def evaluate(root,official,sock,port,loader=load_heads,scheduler=Scheduler,head_source='fit.py'):
    proto=json.loads((root/'protocol.json').read_text());bank=loader(root)
    assets=AnchorAssets()
    language=root/'new_language.npz'
    if language.is_file():
        parity=json.loads((root/'language_parity.json').read_text())
        if hashlib.sha256(language.read_bytes()).hexdigest()!=parity['file_sha256']:raise ValueError('New text feature checksum changed')
        with np.load(language) as x:
            first=len(assets.words)
            for index,text in enumerate(x['sentences']):
                name=assets._clean(str(text))
                if name in assets.task_ids:raise ValueError('Novel task instruction already registered')
                assets.task_ids[name]=first+index
            assets.words=torch.cat([assets.words,torch.as_tensor(x['tokens'],device=assets.device,dtype=assets.words.dtype)])
            assets.wordmask=torch.cat([assets.wordmask,torch.as_tensor(x['mask'],device=assets.device,dtype=assets.wordmask.dtype)])
    out=root/'native';out.mkdir(exist_ok=True)
    modes=proto['modes']
    contract={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
        [('heads',root/'heads/lock.json'),('windows',root/'protocol.json'),('design',root/'code/README.md'),
         ('official',official/'protocol.json'),('inference',Path(__file__)),('heads_source',root/'code'/head_source)]}
    if language.is_file():contract['new_language']=parity['file_sha256']
    lock=out/'lock.json';encoded=json.dumps(contract,sort_keys=True)
    if lock.exists() and lock.read_text()!=encoded:raise ValueError('Foundation timing deployment changed')
    lock.write_text(encoded)
    sims=[]
    try:
        for j in range(len(modes)):
            sims.append(Sim(port=port+j,server=str(official/'code/sim_server.py'),log=str(root/'logs'/f'engine{j}.log')))
        with Client(sock,family='AF_UNIX') as conn, ThreadPoolExecutor(max_workers=3) as pool:
            for case in proto['native_panel']:
                tid=case['task'];start=case['init'];key=f't{tid:02d}_i{start:02d}'
                if all((out/(key+'_'+m+'.npz')).exists() for m in modes):continue
                observations=list(pool.map(lambda s:s.fresh_reset(case['suite'],tid,start),sims))
                sig=list(pool.map(lambda s:s.fingerprint(),sims))
                camera=[hashlib.sha256(r['img'].tobytes()+r['wrist'].tobytes()+r['state'].tobytes()).hexdigest() for r in observations]
                if len(set(sig))!=1 or len(set(camera))!=1:raise ValueError('Unequal native worlds or cameras')
                for j,mode in enumerate(modes):
                    obs=observations[j];state=assets.state(assets.task_id(obs['task']))
                    clock=scheduler(mode,bank.get(mode,[]))
                    prev=np.zeros(7,np.float32);starts=[];plans=[];actions=[];qs=[];scores=[];frames=[];wrist=[];frame_times=[]
                    for t in range(obs['max_steps']):
                        if t%12==0:
                            frames.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());frame_times.append(t)
                        if mode=='fixed8' or not getattr(clock,'needs_scene',True):z=torch.zeros(256,device='cuda')
                        else:z=state.observe(assets.vision_batch([obs['img']])[0])
                        cut,score=clock.tick(t,z,obs['state'],prev);scores.append(score)
                        if cut:
                            seed=int.from_bytes(hashlib.sha256(f'fclock/{tid}/{start}/{len(starts)}'.encode()).digest()[:8],'little')
                            starts.append(t);conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=seed))
                            plan=conn.recv()
                            if plan.shape!=(10,7) or not np.isfinite(plan).all():raise ValueError('Invalid pi0.5 motion')
                            plans.append(plan)
                            if hasattr(clock,'observe_plan'):
                                clock.observe_plan(plan)
                        age=t-starts[-1]
                        if age not in range(10):raise ValueError('Foundation prediction exhausted')
                        prev=plans[-1][age].copy();actions.append(prev);qs.append(obs['state'])
                        response=sims[j].step(prev);obs.update(response)
                        if response['done']:break
                    n=len(actions);cuts=np.array(starts);frames.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());frame_times.append(n)
                    for block in range(n//16):
                        c=cuts[(cuts>=16*block)&(cuts<16*(block+1))]
                        if len(c)!=2 or c[0]!=16*block or c[1]-c[0] not in range(6,11):raise ValueError('Planning quota differs')
                    file=out/(key+'_'+mode+'.npz');tmp=file.with_suffix('.part')
                    with tmp.open('wb') as f:np.savez_compressed(f,task=tid,init=start,mode=mode,success=bool(obs['success']),
                        steps=n,sim_digest=sig[j],camera_digest=camera[j],cuts=cuts,plans=np.stack(plans),action=np.stack(actions),
                        q=np.stack(qs),scores=scores,rgb=np.stack(frames),wrist=np.stack(wrist),frame_times=frame_times)
                    tmp.replace(file)
                print(key,flush=True)
            conn.send(None)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket');p.add_argument('--port',type=int,default=17640)
    a=p.parse_args();evaluate(a.root,a.official,a.socket,a.port)
