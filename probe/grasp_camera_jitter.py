"""Fixed-checkpoint, decision-camera-only stress test on matched instructions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from grasp_branch_features import BranchFeatures
from score import BranchScorer
from twin_gate import choose


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def shift(frames,radius,seed):
    rng=np.random.default_rng(seed)
    shifted=np.empty_like(frames)
    for j,frame in enumerate(frames):
        y,x=rng.integers(-radius,radius+1,2)
        padded=np.pad(frame,((radius,radius),(radius,radius),(0,0)),mode='reflect')
        shifted[j]=padded[radius+y:radius+y+frame.shape[0],radius+x:radius+x+frame.shape[1]]
    return shifted


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=read(root/'test.jsonl')
    names=[s+'_'+m+'_both' for s in ('raw','inertia') for m in ('geometry','value')]
    scorers={k:BranchScorer(root/'models'/(k+'.pt')) for k in names}
    enc=BranchFeatures()
    clean={k:{r['id']:r for r in read(root/'decisions'/(k+'_b50.jsonl'))} for k in names}
    labels={r['id']:r for r in rows}
    prefix_ids=sorted({r['path'] for r in rows})
    records=[]
    for radius,rep in [(x,j) for x in (1,3) for j in (17,29)]:
        scores={k:[] for k in names}
        distances={s:[] for s in ('raw','inertia')}
        for path in prefix_ids:
            with np.load(root/path) as z:
                rgb=z['rgb'];q=z['proprio'];a=z['prev_action']
            uid=Path(path).stem
            seed=int.from_bytes(hashlib.sha256((uid+'-'+str(rep)).encode()).digest()[:4],'big')
            shifted=shift(rgb,radius,seed)
            features=enc(shifted)
            with np.load(root/'features'/Path(path).name) as ref:
                for source,new in features.items():
                    original=ref[source].astype(np.float32)
                    natural=np.linalg.norm(np.diff(original,axis=0),axis=1).mean()
                    distances[source].append(float(np.linalg.norm(original-new,axis=1).mean()/max(natural,1e-8)))
            keys=[uid+'_white',uid+'_red']
            for k,scorer in scorers.items():
                v=features[scorer.meta['source']]
                y=scorer.score_feature_batch([(v,q,a)]*2,[labels[s]['instruction'] for s in keys])
                scores[k].extend([dict(id=s,score=val) for s,val in zip(keys,y)])
        for k in names:
            threshold=next(z for z in json.loads((root/'decisions'/(k+'_thresholds.json')).read_text()) if z['budget']==.5)
            chosen=choose(scores[k],threshold)
            correct=0;changed=0
            for row in chosen:
                uid,color=row['id'].rsplit('_',1)
                j=('white','red').index(color);retry=row['replan']
                physical=json.loads((root/'visual'/(uid+'.json')).read_text())['success']
                correct+=int(physical[j+1 if retry else 0][j])
                changed+=int(retry!=clean[k][row['id']]['replan'])
            records.append(dict(radius=radius,noise_seed=rep,policy=k,placed=correct,
                                calls=sum(r['replan'] for r in chosen),flipped=changed,
                                median_feature_change_over_motion=float(np.median(distances[scorers[k].meta['source']]))))
        (out/'scores.json').write_text(json.dumps(records,indent=2))
        print('completed',radius,rep,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.root,a.out)
