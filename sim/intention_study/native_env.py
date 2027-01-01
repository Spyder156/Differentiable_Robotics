"""Public image and proprioception transport for closed-loop LIBERO policies."""
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
from PIL import Image
from sim_client import Sim


ROOT = Path('/workspace/intention_study')


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def language_key(text):
    return re.sub('[^a-z0-9 ]','',text.lower()).strip()


class Language:
    def __init__(self,inputs):
        inputs=Path(inputs)
        with np.load(inputs/'text_clip.npz',allow_pickle=False) as values:
            mask=values['mask'];self.words=((values['tokens']*mask[...,None]).sum(1)/mask.sum(1)[:,None]).astype(np.float32)
        self.ids={language_key(v):int(k) for k,v in json.loads((inputs/'tasks.json').read_text()).items()}
        assert len(self.ids)==len(self.words)==40 and self.words.shape==(40,512)

    def __call__(self,instruction):
        return self.words[self.ids[language_key(instruction)]].copy()


def rgb56(img):
    return np.asarray(Image.fromarray(img).convert('RGB').resize((56,56),Image.Resampling.BICUBIC)).copy()


class NativeEnvironment:
    def __init__(self,port,root=ROOT):
        root=Path(root);logs=root/'native/logs';logs.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
        os.environ['LIBERO_CONFIG_PATH']=str(root/'cfg');self.client=Sim(port,venv=os.environ.get('INTENTION_SIM_PYTHON','/opt/aktok_recovery_sim/venv/bin/python'),server=str(root/'code/sim_checked.py'),log=str(logs/f'engine_{port}.log'))
        self.steps=0;self.obs=None

    def reset(self,suite,task,layout):
        self.obs=self.client.fresh_reset(suite,int(task),int(layout));self.steps=0
        assert int(layout)<self.obs['n_init'] and self.obs['state'].shape==(8,)
        return self.obs

    def step(self,action):
        action=np.asarray(action,np.float32);assert action.shape==(7,) and np.isfinite(action).all()
        if self.obs is None or self.obs.get('done',False):raise RuntimeError('New episode reset required')
        self.obs=self.client.step(action);self.steps+=1;return self.obs

    def fingerprint(self):return self.client.fingerprint()

    def signature(self):
        return [self.fingerprint(),array_hash(self.obs['img']),array_hash(self.obs['wrist']),array_hash(self.obs['state'])]

    def terminal(self):
        self.client._send({'cmd':'attention_terminal'});success=bool(self.client._recv()['success']);assert bool(self.obs.get('done',False))==success
        return success

    def metrics(self):
        self.client._send({'cmd':'intention_metrics'});result=self.client._recv()
        assert len(result['grasp'])==len(result['rise'])==len(result['clauses'])==self.steps+1
        return result

    def close(self):self.client.close()
