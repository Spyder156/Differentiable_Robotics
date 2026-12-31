"""Change rate selection only, preserving the sealed fractional actuator and motor implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import native
import onpolicy_collect as runner
from policy import RatePolicy

HEADS={}
TAPES={}


class Choices:
    def __init__(self,phase,case,arm):
        self.phase=phase;self.case=case;self.arm=arm;self.count=0;self.x=None;self.pending=False;self.fork_fingerprint=''
        self.explored=[];self.source=''

    def predict(self,x):
        idx=self.count;self.count+=1
        if self.phase=='donor':
            other=46 if self.case['layout']==38 else 38
            self.source=f"{self.case['suite']}_t{self.case['task']:02d}_i{other:02d}"
            tape=TAPES[self.source]['tape'];c=tape[idx%len(tape)]
        elif self.phase=='on_test':
            key={'original':'weighted11','nominal_refit':'nominal_refit','coverage_refit':'coverage_refit'}[self.arm]
            return HEADS[key].predict(x)
        else:
            at=self.case['ordinal']
            if idx==at:
                self.x=x.copy();self.pending=True
                c=('normal','slow','hold').index(self.arm)
            else:
                r=hashlib.sha256(f"{self.case['id']}|offer:{idx}".encode()).digest()
                explore=(idx<at and (idx==0 or r[0]%3==0))
                if not explore:return HEADS['weighted11'].predict(x)
                self.explored.append(idx)
                c=1+r[1]%2
        return int(c),np.eye(3,dtype='f')[c]


def exercise(case,arm,motor,clocks,lock):
    chooser=Choices(stage,case,arm);key=case['id']+'_'+arm
    native.HEADS[key]=chooser
    trial=native.rollout(case,'fixed-'+key,motor,clocks,lock)
    operation=next(trial)
    try:
        while True:
            if operation[0]=='step' and chooser.pending:
                chooser.fork_fingerprint=yield 'fingerprint',None
                chooser.pending=False
            obs=yield operation
            try:operation=trial.send(obs)
            except StopIteration as finished:
                row=finished.value
                break
    finally:native.HEADS.pop(key,None)
    row.update(arm=arm,base_rule='fixed10',stage=stage,explored=np.asarray(chooser.explored,int),
               source=chooser.source,fork_physics=chooser.fork_fingerprint,
               decision_x=chooser.x if chooser.x is not None else np.array([],np.float32))
    offered=np.flatnonzero(row['offer'])
    row['fork']=int(offered[case['ordinal']])if chooser.x is not None else -1
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','parent','heads','tapes','second'):p.add_argument('--'+k,type=Path,required=k in ('inputs','parent','heads'))
    p.add_argument('--stage',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--width',type=int,required=True)
    a=p.parse_args();stage=a.stage
    for f in (a.heads,a.second):
        if f:HEADS.update({k:RatePolicy(v)for k,v in torch.load(f,map_location='cpu',weights_only=True).items()})
    if a.tapes:TAPES=json.loads(a.tapes.read_text())
    runner.fork=exercise;runner.main(a)
