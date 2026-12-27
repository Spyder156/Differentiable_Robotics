"""Change only the chart metric of the same learned motor in real goal-conditioned tasks."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from metric_model import MetricMotor,scales
from native import Runner,test


class MetricRunner(Runner):
    def geometry_state(self,x,y):
        return self.m.enriched(x,y)[0]

    def clock_score(self,states):
        return self.m.score(states,self.kind)


class Camera:
    def __init__(self,assets,source):
        self.assets=assets;self.source=source
        self.task_id=assets.task_id;self.wordmask=assets.wordmask;self.words=assets.words
        if source=='inertia':
            from grasp_state import Features
            self.inertia=Features(Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')).cuda().eval()

    @torch.no_grad()
    def vision_batch(self,images):
        if self.source=='raw':return self.assets.vision_batch(images)
        pix=np.stack([np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in images])
        x=torch.as_tensor(pix,device='cuda').permute(0,3,1,2).float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.inertia((x-self.assets.mean)/self.assets.std).float()


def register(dest):
    dest.mkdir(parents=True,exist_ok=True)
    cases=[dict(suite=s,task=t,init=i) for i in (7,26) for s in ('object','spatial','goal','10') for t in (2,7)]
    spec=dict(cases=cases,seeds=[11,22,33],sources=['inertia','raw'],
              arms={'fixed':['fixed'],'direct':['direct'],'whitened':['whitened','native','fixed'],'native':['native','whitened','fixed']},
              primary='Paired successes in an identically initialized goal task. Train native-metric versus naive whitened curvature; compare inference metric swaps at identical weights. All four calls per full 32-control block. Also compare direct and fixed motors. Report familiar vs long-horizon transfer separately.',
              exact='For a given enriched trajectory, multiplying increments by per-coordinate inverse whitening is metric transport: reinstates Euclidean distance on the retained original PCA coordinates without changing representational content.',
              exposure='Fresh starts, task IDs shared with the earlier exact-budget characterization. No metric motor outcomes used to choose the roster.')
    p=dest/'live_protocol.json';v=json.dumps(spec,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Different metric trial protocol')
    p.write_text(v);return spec


def run(root,source,base,code,server):
    spec=register(root)
    sys.path.insert(0,str(code.resolve()));from straight_runtime import VisualStream
    from native_anchor import AnchorAssets
    from sim_client import Sim
    asset=Camera(AnchorAssets(load_vision=source=='raw'),source)
    proj=VisualStream(None,base/'projections.npz',source=source)
    folder=root/('live_'+source);folder.mkdir(exist_ok=True)
    sim=Sim(port=21854+int(source=='raw'),server=str(server.resolve()),log=str(root/('sim_'+source+'.log')))
    try:
        for seed in spec['seeds']:
            for kind,modes in spec['arms'].items():
                key=f'{source}_{kind}_{seed}'
                while not (root/(key+'.json')).is_file():time.sleep(8)
                ck=torch.load(root/(key+'.pt'),map_location='cuda',weights_only=True)
                net=MetricMotor(ck['lang_dim'],scales(base/'projections.npz',source)).cuda().eval();net.load_state_dict(ck['weights'])
                for case in spec['cases']:
                    for mode in modes:test(sim,case,folder,mode,kind,seed,net,ck['stats'],asset,proj,MetricRunner)
        (root/(source+'.complete')).write_text('384 matched native runs completed\n')
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('source',choices=['raw','inertia','register'])
    for k in ('base','code','server'):p.add_argument(k,type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    if a.source=='register':register(a.root)
    else:run(a.root.resolve(),a.source,a.base,a.code,a.server)
