"""Replay submitted commands in a fresh engine and recompute each causally emitted selector score."""
import argparse
from collections import deque
import json
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
from attention_rollout_native import sha,inputs
from attention_selector_runtime import Selector
from sim_client import Sim


def replay(env,root,j,motor,methods):
    arm=j['arm'];name,target=arm.split('_',1);c=j['case']
    file=root/'outputs/live'/(c['id']+'__'+arm+'.npz')
    with np.load(file) as z:
        obs=env.fresh_reset(c['suite'],c['task'],c['layout']);motor.set_goal_text(obs['task'])
        photos=deque(maxlen=5);qs=deque(maxlen=5);used=-1;checks=[];drift=None
        initial=env.fingerprint()==str(z['initial']);n=int(z['steps']);regular=z['pi_ticks'];updated=z['plan_ticks']
        proposed=z['proposals'];held=z['plans'];events=set(z['event_ticks'].tolist())
        front=z['front_hash'];wrist=z['wrist_hash'];q=z['q'];expected=z['utilities'];acts=z['a']
        for t in range(n+1):
            photos.append((obs['img'],obs['wrist']));qs.append(obs['state'])
            equal=sha(obs['img'])==front[t] and sha(obs['wrist'])==wrist[t] and np.array_equal(obs['state'],q[t])
            if not equal and drift is None:drift=t
            if t==n:break
            if t%10==4:
                at=int(np.searchsorted(regular,t,side='left')-1);ix=int(np.searchsorted(updated,t,side='left')-1)
                age=t-int(regular[at]);assert age==4
                views,robot=inputs(photos,qs);out=motor.inspect(views,robot,proposed[at],passes=1)
                if name=='schedule':request=t%40==14;err=None
                else:
                    utility=methods[name].score(out['z_obs'],out['h'],robot,held[ix],t,age)[target]
                    err=abs(float(utility)-float(expected[len(checks)]))
                    request=utility>methods[name].prices[target]
                take=used!=t//40 and (request or t%40==34)
                if take:used=t//40
                checks.append(dict(t=t,sensor_exact=equal,score_error=err,decision_equal=bool(take==(t in events))))
            obs=env.step(acts[t])
        assert len(checks)==len(z['inspect_ticks'])
        return dict(id=c['id'],arm=arm,steps=n,initial_exact=initial,first_sensor_drift=drift,
                    final_fingerprint_exact=env.fingerprint()==str(z['end']),official_stop_equal=bool(obs.get('done'))==bool(z['goal']),
                    checks=checks)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    p.add_argument('--width',type=int,default=2);p.add_argument('--port',type=int,default=28292);a=p.parse_args()
    torch.set_num_threads(1);root=a.root;model=Refiner.load(root/'models/two_11.pt','cpu')
    sels={k:Selector(root/'selector/selector_weights.npz',method=k) for k in ('direct','turn')}
    roster=json.loads((root/'manifests/live.json').read_text())['jobs']
    wanted={(s,6) for s in ('spatial','object','goal')}|{('10',0)}
    roster=[j for j in roster if (j['case']['suite'],j['case']['task']) in wanted]
    assert len(roster)==48
    env=Sim(a.port+a.index,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(root/'code/sim_checked.py'),log=str(root/f'engine_replay_{a.index}.log'))
    folder=root/'replay_checks';folder.mkdir(exist_ok=True)
    try:
        for index,j in enumerate(roster):
            if index%a.width!=a.index:continue
            out=folder/(j['case']['id']+'__'+j['arm']+'.json')
            if out.exists():continue
            value=replay(env,root,j,model,sels);tmp=out.with_suffix('.part');tmp.write_text(json.dumps(value)+'\n');tmp.replace(out)
    finally:env.close()


if __name__=='__main__':main()
