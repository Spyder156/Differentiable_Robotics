"""Recover raw wrist images matching the hashes retained at a rejected native tick."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def digest(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--port',type=int,default=17950)
    p.add_argument('--rounds',type=int,default=12);a=p.parse_args()
    out=a.root/'physics_diag';target='goal_t02_i09';actions=np.load(a.root/('diagnostic_'+target+'.npy'))
    debug=[]
    for f in sorted((a.root/'debug').glob(target+'_*.npz'))[:2]:
        with np.load(f) as d:debug.append({k:d[k].copy() for k in d.files})
    if len(debug)!=2:raise ValueError('Expected two rejected-engine archives')
    bad=np.flatnonzero(debug[0]['wrist']!=debug[1]['wrist']).tolist()
    if bad!=[17]:raise ValueError(f'Unexpected original mismatch {bad}')
    wanted=set(str(d['wrist'][17]) for d in debug)
    outdir=out/'wrist17';outdir.mkdir(exist_ok=True)
    sys.path.insert(0,str(a.root.parent/'foundation/code'))
    from sim_client import Sim
    class Audit(Sim):
        def rpc(self,cmd,**kw):self._send(dict(cmd=cmd,**kw));return self._recv()
    roots={};instances=[];reports=[]
    query_steps=[0,8,16]
    original=dict(query_steps=query_steps,front_equal=bool(np.array_equal(debug[0]['front'],debug[1]['front'])),
                  original_wrist_equal_at_queries=bool(np.array_equal(debug[0]['wrist'][query_steps],debug[1]['wrist'][query_steps])),
                  states_actions_done_equal=all(np.array_equal(debug[0][k],debug[1][k]) for k in ['q','actions','done']),
                  wrist_only_disagreement=bad,wanted=sorted(wanted))
    def write():
        result=dict(original=original,instances=instances,reports=reports)
        if wanted.issubset(roots):
            images=[np.load(roots[h]) for h in sorted(wanted)]
            delta=np.abs(images[0].astype(int)-images[1]);mask=delta.any(-1);yy,xx=np.where(mask)
            result['exact_original_pixel_difference']=dict(
                pixels=int(mask.sum()),elements=int(np.count_nonzero(delta)),total_pixels=mask.size,
                fraction=float(mask.mean()),max=int(delta.max()),mean=float(delta.mean()),l1=int(delta.sum()),
                bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else [],
                coordinate_rgb_examples=[dict(x=int(x),y=int(y),a=images[0][y,x].tolist(),b=images[1][y,x].tolist()) for x,y in zip(xx[:8],yy[:8])])
        tmp=outdir/'report.part';tmp.write_text(json.dumps(result,indent=2));tmp.replace(outdir/'report.json')
    with ExitStack() as st:
        sims=[]
        for j in range(2):
            s=Audit(port=a.port+j,server=str(out/'diagnostic_server.py'),log=str(outdir/f'server{j}.log'));sims.append(s);st.callback(s.close)
        pool=st.enter_context(ThreadPoolExecutor(2))
        def both(fn):return list(pool.map(fn,range(2)))
        history=[('goal',1),('spatial',2),('object',2)]
        for rep in range(a.rounds):
            # Replicate the source collector restart: it retained three unequal native outcomes
            # before encountering goal_t02_i09. Interleave an otherwise fresh-reset probe.
            prior=[]
            if rep%2==0:
                for suite,task in history:
                    name=f'{suite}_t{task:02d}_i09'
                    with np.load(a.root/'pairs'/(name+'.npz')) as d:
                        commands=[d['action'+str(j)].tolist() for j in range(2)];ends=d['success'].tolist()
                    both(lambda j:sims[j].fresh_reset(suite,task,9))
                    records=both(lambda j:sims[j].rpc('audit_bulk',actions=commands[j]))
                    prior.append(dict(name=name,matched=[x['success'] for x in records]==ends))
            obs=both(lambda j:sims[j].fresh_reset('goal',2,9))
            tracked=[[],[]];fields=[]
            def observe(t):
                for j in range(2):
                    tracked[j].append(dict(front=digest(obs[j]['img']),wrist=digest(obs[j]['wrist']),q=digest(obs[j]['state'])))
                    if t==17:
                        h=tracked[j][-1]['wrist']
                        file=outdir/(h+'.npy')
                        if not file.is_file():np.save(file,obs[j]['wrist'])
                        roots[h]=file
            observe(0)
            for t,action in enumerate(actions,1):
                obs=both(lambda j:sims[j].step(action));observe(t)
            if len(actions)!=17:raise ValueError('This assay needs exactly seventeen physical controls')
            states=both(lambda j:sims[j].rpc('audit_hash'));fields=[k for k in states[0] if states[0][k]!=states[1].get(k)]
            renders=both(lambda j:sims[j].rpc('audit_render'))
            for j in range(2):
                score={}
                for k in ['front','wrist']:
                    score[k+'_matches_original_queries']=all(tracked[j][i][k]==debug[0][k][i] for i in query_steps)
                h=tracked[j][-1]['wrist'];direct=renders[j]['robot0_eye_in_hand'];dr=digest(direct)
                if dr in wanted and dr not in roots:
                    f=outdir/(dr+'.npy');np.save(f,direct);roots[dr]=f
                instances.append(dict(rep=rep,engine=j,prior_count=len(prior),wrist=h,raw_rerender=dr,
                    exact_observed_q_history=all(tracked[j][i]['q']==digest(debug[0]['q'][i]) for i in range(18)),**score))
            reports.append(dict(rep=rep,previous=prior,physics_or_model_fields_different=fields,
                                cached_front_equal=np.array_equal(obs[0]['img'],obs[1]['img']),
                                rerender_front_equal=np.array_equal(renders[0]['agentview'],renders[1]['agentview']),
                                rerender_wrist_equal=np.array_equal(renders[0]['robot0_eye_in_hand'],renders[1]['robot0_eye_in_hand'])))
            write()
            print(rep,'raw original wrist variants',len(wanted.intersection(roots)),'of',len(wanted),'native differences',fields,flush=True)
            if wanted.issubset(roots):break


if __name__=='__main__':main()
