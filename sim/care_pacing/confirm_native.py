"""Deploy the three previously sealed policies with the same untouched fixed10 decoder."""
import argparse
from pathlib import Path
import torch
import native
import onpolicy_collect as runner
from policy import RatePolicy


def episode(case,arm,motor,clocks,lock):
    label={'stock':'normal','nominal':'nominal_refit','coverage':'coverage_refit'}[arm]
    row=yield from native.rollout(case,'fixed-'+label,motor,clocks,lock)
    row.update(arm=arm,stage='coverage_confirmation')
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','parent','heads','second'):p.add_argument('--'+k,type=Path,required=k in ('inputs','parent','second'))
    p.add_argument('--stage',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--width',type=int,required=True)
    a=p.parse_args();native.HEADS.update({tag:RatePolicy(v)for tag,v in torch.load(a.second,map_location='cpu',weights_only=True).items()});runner.fork=episode;runner.main(a)
