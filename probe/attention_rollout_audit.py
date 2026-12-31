"""Independently reconstruct observed fork inputs and cached/refreshed controls from physical records."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put,open_allowed


def audit_case(cid,stage,model):
    root=NATIVE/'forks'/stage
    source=root/'exposed'/(cid+'.npz')
    folder=NATIVE/'raw'/stage
    result=dict(id=cid,sensor_sha=digest(source.read_bytes()))
    with np.load(source) as x,np.load(folder/(cid+'__carry.npz')) as z:
        reached=bool(x['reached'])
        assert reached==bool(z['reached']) and str(x['id'])==str(z['id'])
        result['reached']=reached
        if not reached:
            return result
        t=int(x['tick']);assert t==int(z['candidate'])
        ticks=np.maximum(0,np.arange(t-8,t+1));prior=np.r_[np.zeros((1,7),'f'),z['a']]
        np.testing.assert_array_equal(x['q9'],z['q'][ticks])
        np.testing.assert_array_equal(x['prev9'],prior[ticks])
        np.testing.assert_array_equal(x['q'],x['q9'][-1])
        np.testing.assert_array_equal(x['previous'],x['prev9'][-1])
        previous,current=x['q9'][-2:]
        delta=np.r_[current[:3]-previous[:3],
                    (Rotation.from_rotvec(current[3:6])*Rotation.from_rotvec(previous[3:6]).inv()).as_rotvec(),
                    abs(current[6]-current[7])-abs(previous[6]-previous[7])].astype('f')
        np.testing.assert_array_equal(x['robot'],np.r_[current,delta])
        np.testing.assert_array_equal(x['rgb9'][::2],x['rgb5'])
        np.testing.assert_array_equal(x['rgb5'][-3:],x['rgb'])
        pos=np.searchsorted(z['pi_ticks'],t,side='left')-1
        np.testing.assert_array_equal(x['base'],z['proposals'][pos])
        idx=np.searchsorted(z['plan_ticks'],t,side='left')-1
        np.testing.assert_array_equal(x['held'],z['plans'][idx])
        assert int(x['age'])==t-int(z['pi_ticks'][pos])==4
        model.set_goal_text(str(x['instruction']))
        replay=model.inspect(x['rgb'],x['robot'],x['base'],passes=1)
        result['max_observation_error']=float(abs(replay['z_obs']-x['z_obs']).max())
        result['max_decoder_error']=float(abs(replay['h']-x['h']).max())
        assert max(result['max_observation_error'],result['max_decoder_error'])<3e-4
        for arm in ('carry','extra_pass','refresh'):
            with np.load(folder/(cid+'__'+arm+'.npz')) as a:
                if not bool(a['reached']):continue
                if arm=='carry':
                    assert t not in a['plan_ticks'] and t not in a['pi_ticks']
                else:
                    k=int(np.flatnonzero(a['plan_ticks']==t)[0])
                    if arm=='extra_pass':
                        assert t not in a['pi_ticks'] and a['source_query'][k]==t-4 and a['slot'][t]==4
                    else:
                        assert t in a['pi_ticks'] and a['source_query'][k]==t and a['slot'][t]==0
        if int(z['perturb']):
            a=z['a'];pre=np.arange(t-4,t)
            i=np.searchsorted(z['plan_ticks'],pre,side='right')-1
            scheduled=z['plans'][i,z['slot'][pre]]
            result['pulse_dx']=list(map(float,a[pre,0]-scheduled[:,0]))
            result['achieved_eef_mm']=(1000*(z['q'][t,:3]-z['q'][t-4,:3])).tolist()
    return result


def run(stage):
    import torch
    from attention_motor import Refiner
    torch.set_num_threads(1)
    folder=NATIVE/'forks'/stage
    if not (folder/'verified.json').is_file() or not open_allowed(stage):return
    if (folder/'sensor_replay.json').exists():return
    model_path=NATIVE.parent/'goal_fit/two_11.pt'
    model=Refiner.load(model_path,'cpu')
    rewards=json.loads((folder/'rewards.json').read_text())
    cases=[audit_case(r['id'],stage,model) for r in rewards]
    reached=[r for r in cases if r['reached']]
    put(folder/'sensor_replay.json',dict(cases=cases,reached=len(reached),registered=len(cases),
        max_observation_error=max((r['max_observation_error'] for r in reached),default=0.),
        max_decoder_error=max((r['max_decoder_error'] for r in reached),default=0.),
        policy_sha=digest(model_path.read_bytes()),rewards_sha=digest((folder/'rewards.json').read_bytes())))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stages',nargs='*',default=('fit','validation','test','disturbed'))
    for stage in ap.parse_args().stages:run(stage)


if __name__=='__main__':
    main()
