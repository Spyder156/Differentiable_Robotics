"""Compose the one-decision outcome reader into an equal-budget closed-loop policy."""
import argparse
from collections import deque
import json
from multiprocessing.connection import Client
from pathlib import Path
import sys
import numpy as np
import torch

from decision_features import describe,intervals
from forks import emit,op
from natural import Sim,case_name,digest,infer,seed_at
from read_returns import Mixer


class OnlineClock:
    def __init__(self,root):
        sys.path.insert(0,str(root/'encoder/code'))
        from native_anchor import AnchorAssets
        from straight_model import World
        from straight_runtime import VisualStream
        self.assets=AnchorAssets()
        path=root/'encoder/models/small_straight_11.pt'
        self.stream=VisualStream(path,root/'encoder/projections.npz')
        ck=torch.load(path,map_location='cuda',weights_only=True)
        self.world=World(ck['large']).cuda().eval();self.world.load_state_dict(ck['world'])
        self.stats=ck['action_norm']
        self.threshold=json.loads((root/'readers.json').read_text())['thresholds']
        self.ensembles={}
        for method in ('direct','signed','forecast_direct','forecast_signed'):
            heads=[]
            for seed in (11,22,33):
                record=torch.load(root/'mixers'/f'straight_{method}_{seed}.pt',map_location='cpu',weights_only=True)
                model=Mixer(record['width'],record['context']).eval()
                model.load_state_dict(record['state']);heads.append((model,record))
            self.ensembles[method]=heads

    def on_issue(self,result):
        self.issue_result=result

    def context(self,text,plan,method):
        return torch.cat((text,torch.as_tensor(plan,device=text.device,dtype=torch.float32).flatten()))

    @torch.no_grad()
    def score(self,images,robot,actions,plan,instruction,method):
        head=method.removeprefix('fusion_')
        device='cuda'
        task=self.assets.task_id(instruction)
        text=self.assets.words[task][self.assets.wordmask[task].bool()].mean(0)
        z=self.stream.from_raw(self.assets.vision_batch(list(images)),native=True)
        q=torch.as_tensor(np.stack(robot),device=device,dtype=torch.float32)
        n=len(q)
        a=torch.as_tensor(np.asarray(list(actions)[-(n-1):]),device=device,dtype=torch.float32)
        # The preceding command for the initial history observation is zero in the training extractor.
        controls=torch.cat((torch.zeros(1,7,device=device),a))
        assert n==len(controls)
        v=describe(z)
        x=torch.cat((v,q,controls),dim=1)
        if n<8:
            x=torch.cat((x[:1].expand(8-n,-1),x))
        expected=x[-1].clone()
        if head.startswith('forecast_') and n>=5:
            pred=self.world.predict(z[-5:-1][None],intervals(a[-4:],self.stats))[:,0]
            expected[:v.shape[-1]]=describe(pred)[0]
        c=self.context(text,plan,method).float().cpu()
        x=x.cpu();expected=expected.cpu()
        scores=[]
        for model,r in self.ensembles[method]:
            scores.append(model(((x-r['x_mean'])/r['x_sd'])[None],((c-r['c_mean'])/r['c_sd'])[None],head,
                                ((expected-r['x_mean'])/r['x_sd'])[None]).item())
        score=np.mean(scores)
        return float(score),2 if score>self.threshold['straight_'+method] else 10


def execute(path,case,mode,condition,sim,conn,reader):
    if path.is_file():return
    obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
    initial=sim.fingerprint();frame=digest(obs);origin=op(sim,'target_origin')
    ims=deque(maxlen=8);qs=deque(maxlen=8);past=deque(maxlen=7)
    commands=[];queries=[];plans=[];choices=[];scores=[];records=[];ticks=[];onset=None;choose=6;pending=False
    for t in range(obs['max_steps']):
        age=t%12
        if age==0:
            pending=False
            if onset is None and t>=12:
                q=op(sim,'approach_probe',z=origin)
                pending=(q['xy']<.14 and -.01<q['gap']<.20 and abs(q['height'])<.02) or t>=60
        if age==2 and pending:
            result=op(sim,'move_subject',amount=.065 if condition=='shift' else 0.,seed=seed_at(case,0,'live-shift'))
            result.pop('intervention');obs.update(result);onset=t;pending=False
        ims.append(obs['img'][::2,::2].copy());qs.append(obs['state'].copy())
        if age==2 and mode not in ('fixed6','geo'):
            score,choose=reader.score(ims,qs,past,plans[-1],obs['task'],mode);scores.append(score);choices.append(choose)
        if age==0 or age==choose:
            result=infer(conn,obs,seed_at(case,len(queries),'live'))
            queries.append(t);plans.append(result['plan']);issued=t
            if age==0:reader.on_issue(result)
            if age==0 and mode in ('fixed6','geo'):
                choose=6 if mode=='fixed6' else int(np.clip(result['k'],2,10));choices.append(choose)
        a=plans[-1][t-issued].copy()
        if age==0 or age==2 or age==choose:records.append(ims[-1]);ticks.append(t)
        past.append(a);commands.append(a);obs.update(sim.step(a))
        if obs['done']:break
    records.append(obs['img'][::2,::2]);ticks.append(len(commands))
    for base in range(0,len(commands)-11,12):
        assert sum(base<=i<base+12 for i in queries)==2
    emit(path,**case,instruction=obs['task'],mode=mode,condition=condition,initial=initial,frame=frame,success=bool(obs['success']),
         steps=len(commands),onset=-1 if onset is None else onset,choices=choices,score=scores,cuts=queries,plan=plans,commands=commands,rgb=records,ticks=ticks)
    print(path.stem,int(obs['success']),len(commands),len(queries),flush=True)


def main(root,socket,server):
    spec=json.loads((root/'live_protocol.json').read_text());folder=root/'live';folder.mkdir(exist_ok=True)
    reader=OnlineClock(root);sim=Sim(port=21624,server=str(server),log=str(root/'live_sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for case in spec['roster']:
                for condition in spec['changes']:
                    for mode in spec['variants']:
                        execute(folder/(case_name(case)+'_'+condition+'_'+mode+'.npz'),case,mode,condition,sim,conn,reader)
            conn.send(None)
    finally:sim.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('socket');ap.add_argument('server',type=Path)
    a=ap.parse_args();main(a.root.resolve(),a.socket,a.server)
