"""Run the exact trained camera, action planner and causal gate in native LIBERO."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from native_engine import Native,SUITES
from policy import Actor
from clock import Clock
from pixel_camera import PixelCamera
from train_actor import language
from train import sha,atomic


class TaskLookup:
    def __init__(self,path):
        clean=lambda s:re.sub('[^a-z0-9 ]','',s.lower()).strip()
        self.ids={clean(v):int(k) for k,v in json.loads(path.read_text()).items()};self.clean=clean
    def task_id(self,name):return self.ids[self.clean(name)]


class Online:
    def __init__(self,workspace,deploy,checkpoint,variant):
        self.variant=variant;self.seed=11;self.ck=sha(checkpoint);self.cache={};self.vision=TaskLookup(workspace/'tasks.json')
        self.lang=language(deploy);hub=workspace/'hf/hub/models--facebook--dinov2-base'
        snap=hub/'snapshots'/(hub/'refs/main').read_text().strip()
        self.camera=PixelCamera(snap,deploy/'projections.npz').cuda().eval()
        ck=torch.load(checkpoint,weights_only=True,map_location='cuda');self.camera.encoder.load_state_dict(ck['encoder'])
        if ck.get('block'):
            self.camera.backbone.encoder.layer[-1].load_state_dict(ck['block']);self.camera.backbone.layernorm.load_state_dict(ck['layernorm'])
        self.actor=Actor().cuda().eval();self.actor.load_state_dict(ck['actor'])
        kind='direct' if variant.endswith('direct') else 'signed';self.clock=Clock(kind).cuda().eval();self.clock.load_state_dict(ck['clock']);self.th=float(ck['threshold']);self.kind=kind
        self.spec_hash=hashlib.sha256((self.ck+sha(deploy/'protocol.json')+sha(Path(__file__))).encode()).hexdigest()
    def code(self,img,q,prev,task):
        key=hashlib.sha256(img.tobytes()).digest()
        if key not in self.cache:
            raw=np.asarray(Image.fromarray(img).resize((224,224),Image.Resampling.BICUBIC)).copy()
            if len(self.cache)>1000:self.cache.clear()
            self.cache[key]=self.camera.from_rgb(raw[None]).half().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):return self.actor.observe(self.cache[key][:,None],q[None,None],prev[None,None],self.lang[task:task+1])[0,0].float()


def run(deploy,variant,checkpoint,port):
    jobs=[(su,t,init) for init in (17,40) for t in (0,7) for su in SUITES]
    bank=Online(Path('/workspace/aktok'),deploy,checkpoint,variant)
    native=Native(deploy,port,width=2)
    try:
        for kind in ['fixed',bank.kind]:
            dest=deploy/'current_results'/variant/kind
            native.run(bank,kind,None if kind=='fixed' else bank.clock,bank.th,'' if kind=='fixed' else bank.ck,jobs,dest)
            assert len(list(dest.glob('*.npz')))==16
    finally:native.close()
    atomic(deploy/'current_results'/variant/'complete.json',dict(weight=sha(checkpoint),policy_hash=bank.spec_hash,records={str(p.relative_to(deploy/'current_results'/variant)):sha(p) for p in (deploy/'current_results'/variant).glob('*/*.npz')},initials=[17,40],task_indices=[0,7],suites=list(SUITES)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('deploy',type=Path);p.add_argument('variant');p.add_argument('checkpoint',type=Path);p.add_argument('--port',type=int,default=17990);a=p.parse_args();torch.set_num_threads(2);run(a.deploy,a.variant,a.checkpoint,a.port)

