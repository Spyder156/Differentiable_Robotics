"""Independent same-weights physical target-error intervention for the trajectory follower."""
from pathlib import Path
import json
import numpy as np
import torch
import native_engine as runtime
from native_engine import SUITES
from train_actor import ROOT,digest
from follower import Follower

CASES=[(su,0,i) for i in (12,42) for su in SUITES]


class Deployment(Follower):
    def plan(self,*args,**kwargs):
        commands,pose,kl=super().plan(*args,**kwargs);self.latest_forecast=pose.float();return commands,pose,kl


class TrackerEpisode(runtime.Episode):
    def action(self,obs):
        t=len(self.a);cmd=super().action(obs)
        if self.b.mode=='act':return cmd
        cur=torch.as_tensor(obs['state'],device='cuda',dtype=torch.float32)
        if self.calls[-1]==t:self.ref=cur[None,:]+self.b.actor.latest_forecast[0]*self.b.actor.qs
        age=t-self.calls[-1];last=cur if t==0 else torch.as_tensor(self.q[t-1],dtype=torch.float32,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            val=self.b.actor.control(self.ref[age+3][None],cur[None],last[None],cur.new_zeros(1),zero=self.b.mode=='zero')
        native=self.b.actor.native(val.float())[0].cpu().numpy();native[6]=self.plan[age,6]
        self.proposed[-1]=native.copy()
        if self.stress and 26<=t<=31:native[0]=.8 if (self.case[1]+self.case[2])%2 else -.8
        self.a[-1]=native;return native


def run():
    runtime.Episode=TrackerEpisode;engine=runtime.Native(ROOT,18710)
    try:
        for seed in (11,22):
            for rep in ('dino','straight'):
                folder=ROOT/'native/follower';ck=ROOT/'followers'/f'{rep}_{seed}.pt'
                import time
                while not (ck.is_file() and ck.with_suffix('.json').is_file() and (ROOT/'models'/f'{rep}_{seed}.json').is_file()):time.sleep(10)
                b=runtime.Assets(ROOT,rep,seed)
                for mode in ('act','follower','zero'):
                    b.mode=mode
                    if mode!='act':
                        b.actor=Deployment().cuda().eval();b.ck=digest(ck)
                        if b.ck!=json.loads(ck.with_suffix('.json').read_text())['weight']:raise ValueError('Changed follower')
                        b.actor.load_state_dict(torch.load(ck,weights_only=True))
                    spec=dict(variant=rep,seed=seed,mode=mode,ck=b.ck,base= (ROOT/'locks'/f'{rep}_{seed}.json').read_text(),
                              tracking_code=digest(Path(__file__)),architecture=digest(Path(__file__).with_name('follower.py')),protocol=digest(Path(__file__).with_name('FOLLOWER.md')))
                    body=json.dumps(spec,sort_keys=True);lp=ROOT/'locks'/f'follower_{rep}_{seed}_{mode}.json'
                    if lp.is_file() and lp.read_text()!=body:raise ValueError('Changed tracking deployment')
                    lp.write_text(body);b.spec_hash=digest(lp)
                    for stress in (False,True):engine.run(b,'fixed',None,0.,'',CASES,folder/f'{rep}_{seed}_{mode}_{int(stress)}',stress=stress)
    finally:engine.close()


if __name__=='__main__':run()
