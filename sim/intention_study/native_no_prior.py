"""Apply the actual dedicated history encoder on each new camera observation."""
import argparse
import json
import time

import torch

from native_env import Language, NativeEnvironment
from native_run import Episode, ROOT, atomic_json, digest
from no_prior_motor import NoPriorPolicy


class LiveActor:
    def __init__(self,path,receipt,job):
        self.identity=digest(path)
        assert receipt['sha256']==self.identity and receipt['case']==job['condition']
        assert receipt['seed']==job['seed'] and receipt['updates']==1800
        self.policy=NoPriorPolicy.load(path)
        assert self.policy.model.removed==(job['condition']=='removed')

    def get(self,job):
        self.policy.reset()
        return self,self.identity

    def observe(self,episode):
        obs=episode.obs
        self.reply=self.policy.step(obs['img'],obs['wrist'],obs['state'],episode.prev,episode.lang,episode.t)
        return self.policy.base[-1]

    def step_base(self,base,tick):
        assert tick==self.policy.last_tick and base.data_ptr()==self.policy.base[-1].data_ptr()
        return self.reply


def run(slot,width,port,cohort):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=ROOT/'native'
    model_root=ROOT/'no_prior'
    packet=json.loads((root/cohort/'roster.json').read_text())
    while not (model_root/'selected.json').is_file():
        time.sleep(15)
    frozen=json.loads((model_root/'selected.json').read_text())['weights']
    language=Language(root/'inputs')
    env=NativeEnvironment(port)
    try:
        for job in packet['variants']:
            name=job['condition']+'_'+str(job['seed'])
            path=model_root/'models'/(name+'_1800.pt')
            assert frozen[name]==digest(path)
            if 'checkpoint_sha256' in job:assert job['checkpoint_sha256']==frozen[name]
            actor=LiveActor(path,json.loads(path.with_suffix('.json').read_text()),job)
            for case in packet['cases'][slot::width]:
                key=case['id']
                target=root/'trials'/job['tag']/(key+'.npz')
                receipt=root/'digests'/job['tag']/(key+'.json')
                if target.exists():
                    if not receipt.exists():
                        atomic_json(receipt,dict(sha256=digest(target),bytes=target.stat().st_size))
                    assert digest(target)==json.loads(receipt.read_text())['sha256']
                    continue
                obs=env.reset(case['suite'],case['task'],case['layout'])
                ep=Episode(job,case,env,language,actor,obs)
                while ep.t<ep.cap and not ep.obs.get('done'):
                    ep.record_observation()
                    base=actor.observe(ep)
                    ep.obs=env.step(ep.step(base))
                ep.finish()
                print(job['tag'],key,'recorded',flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--slot',type=int,required=True)
    p.add_argument('--width',type=int,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--cohort',choices=('no_prior','no_prior_confirmation'),default='no_prior')
    args=p.parse_args()
    run(args.slot,args.width,args.port,args.cohort)
