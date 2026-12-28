"""Observe a frozen goal reader's abstention and complete its paired alternative."""
from pathlib import Path
from multiprocessing.connection import Client
from hashlib import sha256
import json,sys
import numpy as np
from destination import TwoPlates,GoalCamera,MUGS,PLATES
from actor import Actor
from stable_world import StablePlates
def run(root,shard,groups):
    dest=root/'destination';folder=dest/'test';env=StablePlates(dest/'states');conn=Client('/tmp/dec28_adapt_vision.sock',family='AF_UNIX')
    folder.mkdir(exist_ok=True)
    with np.load(dest/'table_calibration.npz')as c:reader=GoalCamera(conn,c['H'],float(c['z']))
    with np.load(dest/'reference_v2.npz')as f:refs=[f[k].copy()for k in ['alpha','beta']]
    actor=Actor(root,'relative',reader)
    try:
        for g in groups:
            for rep in range(2):
                for mug in range(2):
                    if 2*rep+mug!=shard:continue
                    stem=f'g{g:02}_r{rep}_m{mug}';p=folder/(stem+'.json')
                    if p.exists():continue
                    rows=[];fp=None
                    for target in range(2):
                        rgb,q,prev,digest,initial=env.prefix(g,rep,'empty' if (rep+g)%2 else 'nominal');reader.set_goal(refs[target])
                        if fp is None:fp=digest
                        else:assert fp==digest
                        plate_xyz=np.array([env.body_pose(pl)[0]for pl in PLATES]);reason=None
                        try:actor.start(rgb,q[-1],prev[-1],mug,True)
                        except RuntimeError as exc:
                            if str(exc)!='Image prompt could not locate a destination in the first camera view':raise
                            reason=str(exc)
                        images=[rgb[-1]];acts=[];diagnostic=[]
                        if reason is None:
                            for t in range(actor.duration):
                                cmd=actor.step(env.rgb(),env.state(),t);acts.append(cmd.copy())
                                if t in (0,42,108,150,196):diagnostic.append(float(np.linalg.norm(actor.plate[:2]-env.body_pose(PLATES[target])[0][:2])*1000))
                                env.step(cmd)
                                if (t+1)%16==0 or t+1==actor.duration:images.append(env.rgb())
                        else:
                            xyz=np.array([env.body_pose(pl)[0]for pl in PLATES]);where=env.project(xyz);where[:,1]=127-where[:,1]
                            np.savez_compressed(dest/(stem+f'_abstention_d{target}.npz'),policy_prefix=rgb,query=refs[target],retrospective_plate_xyz=xyz,retrospective_plate_pixels=where)
                        act=np.asarray(acts,dtype='f').reshape(-1,7)
                        np.savez_compressed(folder/(stem+f'_d{target}.npz'),rgb=images,action=act,plate_predictions=np.asarray(reader.observed,dtype='f').reshape(-1,2))
                        rows.append(dict(destination=target,on_plates=env.score(mug),estimate_error_mm=diagnostic,goal_image_sha=sha256(refs[target].tobytes()).hexdigest(),physics_plate_xyz=plate_xyz.tolist(),decision_status='abstained' if reason else 'executed',abstention=reason))
                    p.write_text(json.dumps(dict(group=g,rep=rep,mug=mug,digest=fp,initial=initial,destinations=rows)));print(stem,[r['decision_status']for r in rows],flush=True)
    finally:conn.close();env.env.close()
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),[int(i) for i in sys.argv[3].split(',')])
