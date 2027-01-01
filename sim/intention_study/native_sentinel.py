"""Real frozen-parent qualifications on three prespecified source/validation starts."""
import json,os,time
from pathlib import Path
import numpy as np
from native_env import NativeEnvironment,Language,ROOT,array_hash
from pixel_actor import PixelPolicy
import torch


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');device=os.getenv('INTENTION_DEVICE','cuda');motor=PixelPolicy.load(ROOT/'native/models/fixed_11_9600.pt',device);language=Language(ROOT/'native/inputs');env=NativeEnvironment(31919);folder=ROOT/'native/sentinel';folder.mkdir(exist_ok=True);results=[]
    for suite in ('spatial','object','goal'):
        t0=time.time();obs=env.reset(suite,0,28);start=env.signature();lang=language(obs['task']);maximum=obs['max_steps'];motor.reset();prev=np.zeros(7,'f');qs=[];acts=[];shots=[];fts=[];calls=[];shas=[]
        for tick in range(maximum+1):
            qs.append(obs['state'].copy());shas.append([array_hash(obs['img']),array_hash(obs['wrist'])]);
            if tick%5==0 or obs.get('done') or tick==maximum:shots.append(np.stack([obs[k][::4,::4] for k in ('img','wrist')]));fts.append(tick)
            if obs.get('done') or tick==maximum:break
            action,info=motor.step(obs['img'],obs['wrist'],obs['state'],prev,lang,tick);assert info['start']==(tick%10==0);assert np.array_equal(action,info['proposal'][info['age']]);acts.append(action.copy())
            if info['start']:calls.append(tick)
            obs=env.step(action);prev=action.copy()
        success=env.terminal();metrics=env.metrics();assert bool(metrics['clauses'][-1].all())==success
        row=dict(suite=suite,task=0,layout=28,steps=tick,success=success,queries=len(calls),elapsed=time.time()-t0);p=folder/(suite+'.npz');tmp=p.with_suffix('.part');
        with tmp.open('wb') as f:np.savez_compressed(f,**row,initial=start,q=qs,actions=acts,calls=calls,pixels=shots,ticks=fts,hashes=shas,grasp=metrics['grasp'],rise=metrics['rise'],clauses=metrics['clauses'],targets=metrics['targets'],names=metrics['objects']);
        tmp.replace(p);results.append(row);print(json.dumps(row),flush=True)
    env.close();(folder/'verified.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
