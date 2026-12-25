"""Compare MuJoCo dynamics and rendered pixels separately on a duplicated LIBERO replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

INSERT = '''
    elif m["cmd"].startswith("audit_"):
        command = m["cmd"]
        if command == "audit_bulk":
            for action in m["actions"]:
                obs, reward, done, info = env.step(action)
                img, state, wrist = obs_pack(obs)
            send(conn,dict(success=bool(done),steps=len(m["actions"])))
        elif command == "audit_render":
            from robosuite import macros
            from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
            images = {}
            for camera in ("agentview","robot0_eye_in_hand"):
                im = env.sim.render(camera_name=camera,width=RES,height=RES,depth=False)
                images[camera] = np.ascontiguousarray(im[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1])
            send(conn,images)
        else:
            model = env.sim.model
            data = env.sim.data
            arrays = {}
            model_fields = ("body_pos","body_quat","body_ipos","body_iquat","body_mass","body_inertia","geom_pos","geom_quat","geom_rgba","geom_size","geom_friction","geom_contype","geom_conaffinity","site_pos","site_quat","site_size","cam_pos","cam_quat","cam_fovy","light_pos","light_dir","mat_rgba","mat_texid","tex_rgb","eq_data","qpos0")
            data_fields = ("qpos","qvel","qacc","qacc_warmstart","ctrl","act","mocap_pos","mocap_quat","qfrc_applied","xfrc_applied","qfrc_constraint","qfrc_actuator","efc_force","body_xpos","body_xmat","geom_xpos","geom_xmat","site_xpos","site_xmat","cam_xpos","cam_xmat","sensordata")
            for label, source, fields in (("model", model, model_fields),("data",data,data_fields)):
                for key in fields:
                    if hasattr(source,key): arrays[label+"."+key] = np.asarray(getattr(source,key))[:data.nefc] if key=="efc_force" else np.asarray(getattr(source,key))
            arrays["data.time"] = np.asarray([data.time])
            arrays["robot.command"] = np.asarray(env.robots[0].gripper.current_action)
            arrays["robot.goal_pos"] = np.asarray(env.robots[0].controller.goal_pos)
            arrays["robot.goal_ori"] = np.asarray(env.robots[0].controller.goal_ori)
            arrays["contact.geom_pair"] = np.array([[data.contact[i].geom1,data.contact[i].geom2] for i in range(int(data.ncon))])
            arrays["contact.dist"] = np.array([data.contact[i].dist for i in range(int(data.ncon))])
            if command=="audit_values":
                send(conn,{key:np.array(arrays[key],copy=True) for key in m["keys"]})
            else:
                send(conn,{key:hashlib.sha256(np.ascontiguousarray(val).tobytes()).hexdigest() for key,val in arrays.items()})
'''


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['fresh','history'],required=True);p.add_argument('--actions',type=Path,required=True)
    p.add_argument('--source',default='exact');p.add_argument('--port',type=int,default=17950)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    official=a.root.parent/'foundation';sys.path.insert(0,str(official/'code'))
    from sim_client import Sim
    class InspectSim(Sim):
        def rpc(self,kind,**values):
            self._send(dict(cmd=kind,**values));return self._recv()

    src=(official/'code/sim_server.py').read_text();anchor='    elif m["cmd"] == "fingerprint":'
    assert src.count(anchor)==1
    server=a.out/'diagnostic_server.py';server.write_text(src.replace(anchor,INSERT+'\n'+anchor))
    key='goal_t01_i09';specs=json.loads((a.root/'protocol.json').read_text())['pairs']
    target=next(r for r in specs if r['key']==key)
    tag=a.mode+'_'+a.source
    result=dict(key=key,mode=a.mode,control_source=a.source,prior=[],differences=[])
    def store():
        tmp=a.out/(tag+'.part');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.out/(tag+'.json'))
    with ExitStack() as stack:
        sims=[]
        for j in range(2):
            sim=InspectSim(port=a.port+j,server=str(server),log=str(a.out/f'{tag}_{j}.log'))
            stack.callback(sim.close);sims.append(sim)
        pool=stack.enter_context(ThreadPoolExecutor(2))
        def both(fn):
            return list(pool.map(fn,range(2)))
        if a.mode=='history':
            for r in specs:
                if r['key']==key:break
                path=a.root/'pairs'/(r['key']+'.npz')
                if not path.exists():raise ValueError('Missing actual prior native actions '+r['key'])
                with np.load(path) as z:
                    controls_pair=[z['action'+str(j)].tolist() for j in range(2)]
                    gold=z['success'].astype(bool).tolist()
                both(lambda j:sims[j].fresh_reset(r['suite'],r['task'],r['init']))
                ends=both(lambda j:sims[j].rpc('audit_bulk',actions=controls_pair[j]))
                measured=[v['success'] for v in ends]
                result['prior'].append(dict(key=r['key'],steps=[len(x) for x in controls_pair],
                                            recorded_success=gold,replay_success=measured,match=measured==gold))
                store()
        result['awaiting_commands']=True;store()
        while not a.actions.is_file():time.sleep(2)
        action_file=np.load(a.actions)
        controls=action_file['action0'] if hasattr(action_file,'files') else action_file
        controls=np.asarray(controls)[:target['base']+7]
        result.update(awaiting_commands=False,steps_requested=len(controls),
                      controls_sha256=sha256(np.ascontiguousarray(controls).tobytes()).hexdigest())
        obs=both(lambda j:sims[j].fresh_reset(target['suite'],target['task'],target['init']))
        def inspect(t,seen):
            hashes=both(lambda j:sims[j].rpc('audit_hash'))
            fields=[k for k in hashes[0] if hashes[0][k]!=hashes[1].get(k)]
            cached={k:bool(np.array_equal(seen[0][k],seen[1][k])) for k in ('img','state','wrist')}
            info=dict(t=t,fields=fields,cached=cached)
            if fields:
                q=both(lambda j:sims[j].rpc('audit_values',keys=fields))
                info['values']={}
                for f in fields:
                    u,v=q[0][f],q[1][f]
                    info['values'][f]=dict(shape0=list(u.shape),shape1=list(v.shape))
                    if u.shape==v.shape and u.size:
                        diff=abs(u.astype(float)-v.astype(float))
                        info['values'][f].update(max=float(diff.max()),mean=float(diff.mean()),n=int(np.count_nonzero(diff)))
            if not all(cached.values()) or fields:
                renders=both(lambda j:sims[j].rpc('audit_render'))
                info['rerenders_equal']={k:bool(np.array_equal(renders[0][k],renders[1][k])) for k in renders[0]}
                pics={}
                for j in range(2):
                    for f in ('img','wrist','state'):pics[f+str(j)]=seen[j][f]
                    for f,im in renders[j].items():pics[f+'_render'+str(j)]=im
                np.savez_compressed(a.out/f'{tag}_t{t}.npz',**pics)
            return info
        result['start']=inspect(0,obs);store()
        sampled=[]
        for t,command in enumerate(controls,1):
            obs=both(lambda j:sims[j].step(command))
            observed={k:bool(np.array_equal(obs[0][k],obs[1][k])) for k in ('img','wrist','state')}
            same_done=obs[0]['done']==obs[1]['done']
            if not same_done or not all(observed.values()):
                item=inspect(t,obs);item['done']=[o['done'] for o in obs]
                result['differences'].append(item);store();break
            if t in (32,64,74,75,76,len(controls)):
                sampled.append(inspect(t,obs))
            if obs[0]['done']:break
        result['ticks_replayed']=t
        result['sampled_native_checks']=sampled;store()
    print(tag,'verified previous',len(result['prior']),'ticks',result['ticks_replayed'],'first difference',
          [r['t'] for r in result['differences']],flush=True)


if __name__=='__main__':main()
