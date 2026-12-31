"""Time actual inference operations on three source-suite native camera pairs on the rollout GPU."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from attention_motor import Refiner
from foundation_data import fetch,history,stable
from sim_client import Sim


def timed(call):
    start=perf_counter()
    out=call()
    return out,1000*(perf_counter()-start)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=28290);arg=p.parse_args()
    root=arg.root;torch.set_num_threads(1)
    refiner=Refiner.load(root/'models/two_11.pt','cpu')
    con=Client(str(root/'pi.sock'),family='AF_UNIX')
    env=Sim(arg.port,venv='/opt/aktok_recovery_sim/venv/bin/python',
            server=str(root/'code/sim_checked.py'),log=str(root/'engine_cost.log'))
    records=[]
    try:
        for suite in ('spatial','object','goal'):
            obs=env.fresh_reset(suite,0,26)
            refiner.set_goal_text(obs['task'])
            pair=(obs['img'],obs['wrist']);q=obs['state'];text=obs['task']
            for repeat in range(11):
                plan,pi=timed(lambda:fetch(con,*pair,q,text,stable(('latency',suite,26,repeat))))
                (views,robot),resize=timed(lambda:history([pair]*3,[q,q]))
                (one,cache),first=timed(lambda:refiner.begin(views,robot,plan))
                second,extra=timed(lambda:refiner.finish(cache))
                inspect,check=timed(lambda:refiner.inspect(views,robot,plan,passes=1))
                np.testing.assert_allclose(one,inspect['corrected'],rtol=1e-6,atol=1e-6)
                if repeat:records.append(dict(suite=suite,layout=26,task=0,trial=repeat,
                    pi_ms=pi,stereo_resize_ms=resize,launch_pass_ms=first,cached_second_ms=extra,inspect_ms=check))
    finally:con.close();env.close()
    metrics={}
    for k in [k for k in records[0] if k.endswith('_ms')]:
        x=np.array([r[k] for r in records]);metrics[k]=dict(median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)))
    payload=dict(rows=records,summary=metrics,method='Three familiar-suite official reset images, independent source layout26. Ten measurements per scene after warm-up. Official RPC includes 256px input transport and 224px resize, π0.5 on dedicated 4090; refiner one CPU thread which matches native rollout. No simultaneous native jobs. Physical horizons and actual calls remain separately measured in each scoring record.')
    output=root/'latency.json';tmp=output.with_suffix('.part');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(output)


if __name__=='__main__':main()
