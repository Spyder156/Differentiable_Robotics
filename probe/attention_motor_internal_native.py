"""Clock, source windows and proposal noise are common across full native deployments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,time
import numpy as np
from attention_motor_internal import ROOT,ARMS,NativePolicy
from bank import Encoded
from deploy import Sim,run_batch


def main():
    enc=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    outcomes=ROOT/'native';outcomes.mkdir(exist_ok=True);lanes=int(os.getenv('ATTENTION_INTERNAL_LANES',4))
    envs=[]
    try:
        for i in range(lanes):
            envs.append(Sim(31640+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server='/workspace/attention_native/code/sim_server.py',log=str(ROOT/f'engine{i}.log')))
        with ThreadPoolExecutor(lanes) as pool:
            for layout,secondary in [(22,False),(44,False),(22,True)]:
                for seed in ([11] if secondary else [11,22,33]):
                    folder=outcomes/str(seed);folder.mkdir(exist_ok=True)
                    modes=[('parent',None),('continue',None),('one',None),('two',None)] if not secondary else [('two',1),('two','erase')]
                    for arm,override in modes:
                        suffix=str(override) if override else '';tag=arm+suffix
                        rows=[dict(suite=s,task=t,init=layout,dy=0,donor=None,id=f'{s}_t{t:02d}_i{layout:02d}') for s in ('spatial','object','goal','10') for t in ((0,3,6,9) if s=='10' else (0,4,6,9))]
                        left=[r for r in rows if not (folder/f"{r['id']}_{tag}_at8.npz").exists()]
                        if not left:continue
                        p=NativePolicy(seed,arm,override)
                        for j in range(0,len(left),lanes):run_batch(p,enc,envs,pool,left[j:j+lanes],folder,'at8',variant=tag)
                        del p
            (outcomes/'complete').touch()
    finally:
        for e in envs:e.close()


if __name__=='__main__':main()
