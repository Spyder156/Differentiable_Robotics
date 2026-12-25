"""Use the frozen outcome head to make repeated decisions on a new native pi0.5 cohort."""
import argparse
from pathlib import Path
import numpy as np
import torch

from branch_fit import models
from native import evaluate


class OutcomeClock:
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank;self.history=[];self.second=8
    def tick(self,t,z,q,previous):
        p=torch.as_tensor(np.r_[q,previous],device=z.device)
        self.history=(self.history+[torch.cat([z,p]).float()])[-16:]
        phase=t%16
        if phase==0:self.second=8;return True,np.nan
        value=np.nan
        if self.mode!='fixed8' and t>=16 and phase==6:
            h=torch.stack(self.history)[None]
            value=float(torch.stack([m(h)-th for m,th in self.bank]).mean())
            self.second=6 if value>0 else 10
        return phase==self.second,value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket')
    a=p.parse_args();evaluate(a.root,a.official,a.socket,17670,loader=models,scheduler=OutcomeClock,head_source='branch_fit.py')
