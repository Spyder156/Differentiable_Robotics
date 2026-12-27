"""Replay the prespecified retrieval reference with a measured midpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from effect_templates import fit, predict, unpack
from feedback_score import stats
from pixel_camera import PixelCamera
from secondary_summary import stats as group_stats
from train import atomic, sha


@torch.inference_mode()
def run(root):
    source = root/'counterfactual'
    prior = source/'templates'
    feedback = root/'feedback'
    models = json.loads((prior/'freeze.json').read_text())
    k = models['k']
    assert k == 16
    source_rows = json.loads((source/'protocol.json').read_text())['rows']
    source_h, source_goal, _ = unpack(source, [row for row in source_rows if row['split']=='train'])
    bank = fit(source_h, source_goal)
    items = json.loads((root/'composition/protocol.json').read_text())['items']
    original = {r['key']:r['choice'] for r in json.loads((prior/'composed.json').read_text())['results'][str(k)]}
    camera = PixelCamera(root/'dino',root/'data/projections.npz').cuda().eval()
    rows = []
    features = feedback/'raw_stages'
    features.mkdir(exist_ok=True)
    manifest = {}
    eligible = np.flatnonzero(np.arange(49)//7 != np.arange(49)%7)
    for row in items:
        key=row['key']
        with np.load(root/'composition/scenes'/(key+'.npz')) as case, np.load(feedback/'scenes'/(key+'.npz')) as measured:
            mids=measured['rgb'];ends=case['endpoints']
            imgs=np.concatenate([case['history'],ends])
            # Match the exact batch boundaries of the original source-effect control.
            z=torch.cat([camera.cells(camera.prefix(part)) for part in np.array_split(imgs,3)]).cpu().numpy()
            goal=z[4:];first=z[:4];mid=camera.cells(camera.prefix(mids)).cpu().numpy()
            out=features/(key+'.npz')
            with out.with_suffix('.part').open('wb') as dest:
                np.savez_compressed(dest,initial=first[-1:],midpoint=mid,endpoint=goal,
                    commands=case['actions'],midpoint_q=measured['q'],endpoint_q=case['state'],
                    task=np.asarray(row['task']),key=np.asarray(key))
            out.with_suffix('.part').replace(out)
            manifest[out.name]=sha(out)
            preds=predict(bank,first,k,composed=True).reshape(7,7,17,32)
            old=original[key]
            blind=((preds.reshape(49,17,32)[:,None]-goal[None])**2).mean((2,3)).argmin(0)
            assert np.array_equal(blind,old)
            x,mu,sd,effect=bank
            distance=np.square(x-(first[-1].reshape(-1)-mu)/sd).sum(1)
            neighbors=np.argsort(distance,kind='stable')[:k]
            mean_effect=effect[neighbors].mean(0)
            suffix=mean_effect[:,1]-mean_effect[:,0]
            # Keep choice one and its source-effect estimates fixed. Only the
            # intermediate visual observation passed to the additive model changes.
            observed=mid[:,None]+suffix[None]
            first_choice=blind//7
            score=((observed[:,:,None]-goal[None,None])**2).mean((3,4))
            new=7*first_choice+score[first_choice,:,np.arange(49)].argmin(1)
            rows.append(dict(key=key,task=row['task'],open=stats(blind,eligible,goal,ends,case['state']),
                        reobserve=stats(new,eligible,goal,ends,case['state']),
                        changed=int(np.sum(new[eligible]!=blind[eligible]))))
    assert len(rows)==20
    atomic(features/'manifest.json',dict(records=manifest,cells='Frozen source-projected DINO scene + 16 patch cells, native RGB scale and source whitening, float32',order='endpoint 7 * first_command_index + second_command_index; midpoint first_command_index',stages=sha(feedback/'score_lock.json')))
    means={name:np.stack([np.mean([r[name] for r in rows if r['task']==t],axis=0) for t in range(10)]) for name in ['open','reobserve']}
    summary={name:group_stats(value) for name,value in means.items()}
    summary['paired_delta']=group_stats(means['reobserve']-means['open'])
    summary['changed_fraction']=float(np.mean([r['changed']/42 for r in rows]))
    atomic(feedback/'template.json',dict(source=sha(Path(__file__)),protocol=sha(feedback/'protocol.json'),
        reference=sha(prior/'freeze.json'),k=k,rows=rows,summary=summary))
    print('Nearest source effects',summary['open']['mean'],summary['reobserve']['mean'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(2);run(a.root)

