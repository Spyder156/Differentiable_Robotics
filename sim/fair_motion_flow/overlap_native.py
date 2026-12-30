"""Use a consistent noise value for the same absolute action time in overlapping plans."""
import functools
import json
from pathlib import Path
import sys

import torch

import native
from model import H


def overlap(case,tick,device):
    offset=tick%H;block=tick-offset
    left=native.innovation(case,block,device)
    if not offset:return left
    right=native.innovation(case,block+H,device)
    return torch.cat((left[:,offset:],right[:,:offset]),dim=1)


def main(lane,lanes):
    native.ROOT=Path("/workspace/fair_overlap")
    case=json.loads((native.ROOT/"native_protocol.json").read_text())["final"]["cases"][0]
    checks={}
    for t in (0,3,8,10,19,20,37,40,63):
        a=overlap(case,t,"cpu")
        if t%H==0:assert torch.equal(a,native.innovation(case,t,"cpu"))
        assert torch.equal(a[:,1:],overlap(case,t+1,"cpu")[:,:-1])
        checks[t]=True
    if lane==0:(native.ROOT/"noise_receipt.json").write_text(json.dumps(dict(overlapping_ticks=checks,horizon=H)))
    native.run(lane,lanes,9600,11,"full",port_base=29400,noise_fn=overlap)


if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))

