"""Deploy the trained decision using only the history available at the fork."""
import argparse
import json
from pathlib import Path

import torch

from data import TASK, CONTEXT, load_history, make_batch, read_manifest
from policy import BranchPolicy


class BranchScorer:
    def __init__(self, checkpoint, backbone_root='/workspace/aktok', device='cuda'):
        saved=torch.load(checkpoint,map_location=device,weights_only=True)
        self.meta=saved['meta'];self.transform=saved['transform'];self.models=[];self.device=device
        for weights in saved['models']:
            model=BranchPolicy(**self.meta['config']).to(device)
            model.load_state_dict(weights);self.models.append(model.eval())
        self.vision=None
        self.tracker_path=Path(checkpoint).parent/'landmarks.pt'

    @torch.inference_mode()
    def score_feature_batch(self,histories,goals):
        goal_ids=[self.meta['goals'].index(goal) for goal in goals]
        batch=make_batch(histories,self.transform,goal_ids)
        scores=torch.stack([m(**batch)[0] for m in self.models]).mean(0)
        return scores.cpu().tolist()

    def score(self,rgb,proprio,prev_action,goal=TASK):
        import numpy as np
        if not len(rgb)==len(proprio)==len(prev_action):
            raise ValueError('Live inputs must align by frame')
        source=self.meta['source']
        if source=='none':
            v=np.empty((len(rgb[-CONTEXT:]),0),dtype='float32')
        elif source=='relation':
            from landmarks import LandmarkTracker
            from relation import relation_features
            if self.vision is None:
                self.vision=LandmarkTracker(self.tracker_path,self.device)
            uv,confidence=self.vision(rgb[-CONTEXT:])
            v=relation_features(uv,confidence,rgb.shape[1:3],goal)
        else:
            if self.vision is None:
                from grasp_branch_features import BranchFeatures
                self.vision=BranchFeatures(sources=(source,),device=self.device)
            v=self.vision(rgb[-CONTEXT:])[source]
        return self.score_feature_batch([(v,proprio[-CONTEXT:],prev_action[-CONTEXT:])],[goal])[0]


def score_manifest(args):
    rows=read_manifest(args.manifest)
    if args.split:
        rows=[r for r in rows if r['split']==args.split]
    scorer=BranchScorer(args.model,device=args.device)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    temp=args.out.with_suffix('.part')
    with temp.open('w') as f:
        for start in range(0,len(rows),32):
            chunk=rows[start:start+32]
            histories=[load_history(r,args.dataset,args.features,scorer.meta['source']) for r in chunk]
            scores=scorer.score_feature_batch(histories,[r.get('instruction',TASK) for r in chunk])
            for r,s in zip(chunk,scores):
                f.write(json.dumps(dict(id=r['id'],score=s),allow_nan=False)+'\n')
    temp.replace(args.out)
    print(args.out,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--features',type=Path,required=True)
    p.add_argument('--split');p.add_argument('--device',default='cuda');p.add_argument('--out',type=Path,required=True)
    score_manifest(p.parse_args())
