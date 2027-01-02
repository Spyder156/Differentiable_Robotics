"""Reconstruct target and history coverage from the real, publicly verified source lengths."""
from pathlib import Path
import hashlib,json
import numpy as np
from score import DEFAULT,read,save
def main(root):
    roster=read(root/'registry/episodes.json');meta=read(root/'source/verified.json')['episodes']
    lengths={c['id']:c['frames'] for c in meta if c['split']=='train'};ids=np.array([x['id'] for x in roster if x['split']=='train'])
    assert len(ids)==len(lengths)==800
    total=sum(lengths.values());maps={k:{e:np.zeros(n,bool) for e,n in lengths.items()} for k in ('anchors','targets','history5')}
    h=bytes(32);valid=0;repeated_history=0;report={};milestones=read(root/'profiles/budgets.json')['checkpoints']
    for step in range(1,milestones[-1]+1):
        rng=np.random.default_rng(821279+step);batch=[]
        for _ in range(8):
            e=int(rng.choice(ids));t=int(rng.integers(lengths[e]));batch.append((e,t))
            remain=min(100,lengths[e]-t);valid+=remain;repeated_history+=max(4-t,0)
            maps['anchors'][e][t]=True;maps['targets'][e][t:t+remain]=True;maps['history5'][e][max(0,t-4):t+1]=True
        h=hashlib.sha256(h+np.asarray(batch,dtype='<i4').tobytes()).digest()
        if step in milestones:
            by={k:int(sum(a.sum() for a in v.values())) for k,v in maps.items()}
            for p in (root/'models').glob(f'*_{step}_bc.json'):assert read(p)['source_draw_sha']==h.hex()
            report[str(step)]=dict(source_episodes=len(ids),source_control_ticks=total,minibatches=step,anchor_draws=8*step,unique=by,
                           ordered_targets_requested=step*8*100,nonpadding_ordered_targets=valid,within_window_repeated_leftpad_ticks_geometric=repeated_history,
                           image_reads_native=step*8*2,image_reads_geometry=step*8*10,source_draw_sha=h.hex())
    save(root/'profiles/data_exposure.json',report)
if __name__=='__main__':main(DEFAULT)
