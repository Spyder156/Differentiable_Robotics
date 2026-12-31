"""Closed-loop fixed8 policy comparisons on identical fresh source and excluded starts."""
import hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import jax
import flax.nnx as nnx
from deploy import Sim,Policy,run_batch
from train import unpack
from bank import ROOT,Encoded
from fit import OUT,init
from measured_feedback import increment,normalize

class CarePolicy:
    def __init__(self,seed,arm,blind=False,model_type=None,destination=OUT):
        model,_=init(seed,arm) if model_type is None else init(seed,arm,model_type);graph,template,rest=nnx.split(model,nnx.Param,...)
        path=destination/'runs'/f'{arm}_{seed}'/'step4800.msgpack'
        self.receipt=json.loads(path.with_suffix('.json').read_text());raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==self.receipt['sha256']
        self.params=unpack(raw,template);self.mode='stock'
        self.vision=jax.jit(lambda p,img:nnx.merge(graph,p,rest).base.spatial(img))
        def mix(p,v,q,d,ids,valid,held,age):
            model=nnx.merge(graph,p,rest)
            pref,mask,state=model.encode(v,q,d,ids,valid,held*0 if blind else held,age)
            return pref,mask,state,jax.numpy.zeros(len(q))
        self.mix=jax.jit(mix)
        self.motor=jax.jit(lambda p,pref,mask,n:nnx.merge(graph,p,rest).base.sample(pref,mask,n,4))
def main():
    original=json.loads((ROOT/'native_protocol.json').read_text())['final']['cases']
    states=[dict(c,init=i,id=f"{c['suite']}_t{c['task']:02d}_i{i}_nominal",donor=None) for c in original if c['init']==18 for i in (19,43)]
    assert len(states)==80
    while not (OUT/'delta.json').exists():time.sleep(3)
    norm=json.loads((OUT/'delta.json').read_text());encoder=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    def measured(q,previous):return normalize(increment(q,previous)[0],norm)
    n=int(os.environ.get('CARE_NATIVE_LANES',4))
    envs=[]
    try:
        envs=[Sim(30440+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(ROOT/'sim_server.py'),log=str(OUT/f'engine{i}.log')) for i in range(n)]
        with ThreadPoolExecutor(n) as pool:
            # Complete balanced tests while later training seeds are still running.
            for scope in ('core','all'):
                cases=[c for c in states if (c['task'] in (0,4))==(scope=='core')]
                for seed in (11,22,33):
                    out=OUT/'native'/str(seed);out.mkdir(parents=True,exist_ok=True)
                    for arm in ('parent','stock','residual','sensory','blind_plan'):
                        ck='sensory' if arm=='blind_plan' else arm
                        if arm=='parent':
                            policy=Policy('stock',seed)
                            policy.load(OUT/'parents'/f'stock_{seed}'/'step38400.msgpack')
                        else:
                            while not (OUT/'runs'/f'{ck}_{seed}'/'step4800.json').exists():time.sleep(3)
                            policy=CarePolicy(seed,ck,arm=='blind_plan')
                        todo=[c for c in cases if not (out/f"{c['id']}_{arm}_at8.npz").exists()]
                        for j in range(0,len(todo),n):
                            run_batch(policy,encoder,envs,pool,todo[j:j+n],out,'at8',measured=measured,variant=arm)
                        del policy
                (OUT/f'{scope}.complete').touch()
    finally:
        for env in envs:env.close()
if __name__=='__main__':main()
