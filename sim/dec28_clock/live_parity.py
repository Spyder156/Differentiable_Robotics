"""Replay archived camera, instruction, robot, and commands through each deployed reader."""
import argparse
import json
from pathlib import Path

import numpy as np

from live_fusion import FusedClock


def run(root):
    base=json.loads((root/'readers.json').read_text())
    fused=json.loads((root/'fusion.json').read_text())
    rec=FusedClock(root)
    trials=[]
    for i,row in enumerate(base['rows']):
        key=row['key'];s=row['shock'];split=row['part']
        with np.load(root/'prefixes'/(key+'.npz')) as p,np.load(root/('branches_'+split)/(key+f'_s{s}_late.npz')) as f:
            images=list(p['rgb'][-8:-1])+[f['decision_rgb'][::2,::2]]
            states=list(p['state'][-8:-1])+[f['decision_q']]
            actions=p['action'][-(len(states)-1):];instruction=str(p['name']);plan=p['plan'][-1]
            rec.on_issue(dict(profile=p['profile'][-1],k=p['geo'][-1],motion=p['motion'][-1]))
            errors={};matches={}
            for mode in ('direct','signed','forecast_direct','forecast_signed','fusion_direct','fusion_signed','plan_only'):
                if mode in fused['score']:
                    score=fused['score'][mode][i];th=fused['thresholds'][mode]
                else:
                    k='straight_'+mode;score=np.mean(base['score'][k],axis=0)[i];th=base['thresholds'][k]
                v,age=rec.score(images,states,actions,plan,instruction,mode)
                errors[mode]=abs(float(score)-v);matches[mode]=bool((age==2)==(score>th))
            trials.append(dict(key=key,shock=s,part=split,errors=errors,matches=matches))
    max_error={k:max(t['errors'][k] for t in trials) for k in errors}
    mismatch={k:sum(not t['matches'][k] for t in trials) for k in errors}
    out=dict(cases=len(trials),max_error=max_error,decision_mismatches=mismatch,trials=trials)
    tmp=root/'live_parity.part';tmp.write_text(json.dumps(out,indent=1));tmp.replace(root/'live_parity.json')
    print(max_error,mismatch,flush=True)
    if max(max_error.values())>.002 or sum(mismatch.values())>0:
        raise ValueError('Deployed heads diverge from training-side inference')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
