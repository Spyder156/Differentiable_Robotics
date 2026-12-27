"""Study interventions used only by the test environment and excluded from all policy inputs."""
import numpy as np


def target(env):
    subject=env.parsed_problem['goal_state'][0][1]
    obj=env.objects_dict[subject]
    joint=obj.joints[0]
    pose=np.asarray(env.sim.data.get_joint_qpos(joint)).copy()
    if pose.shape!=(7,):raise ValueError('Registered subject is not a free object')
    return subject,joint,pose


def probe(env,obs,initial):
    name,joint,p=target(env)
    eef=obs['robot0_eef_pos']
    return dict(target=name,height=float(p[2]-initial),gap=float(eef[2]-p[2]),xy=float(np.linalg.norm(p[:2]-eef[:2])))


def move(wrapper,obs,amount,seed):
    env=wrapper.env
    name,joint,p=target(env)
    rng=np.random.default_rng(seed)
    angle=rng.uniform(-np.pi,np.pi)
    dst=p.copy()
    if amount:
        others=[]
        for n,obj in env.objects_dict.items():
            if n==name or len(obj.joints)!=1:continue
            nearest=np.asarray(env.sim.data.get_joint_qpos(obj.joints[0]))
            if nearest.shape==(7,) and abs(nearest[2]-p[2])<.13:others.append(nearest[:2].copy())
        # Among reproducible directions, prefer clearance from other tabletop objects.
        phi=angle+np.arange(8)*np.pi/4
        candidates=p[:2]+amount*np.c_[np.cos(phi),np.sin(phi)]
        scores=[min([np.linalg.norm(q-o) for o in others]+[.15]) for q in candidates]
        dst[:2]=candidates[np.argmax(scores)]
        env.sim.data.set_joint_qpos(joint,dst)
    env.sim.forward()
    env._update_observables(force=True)
    fresh=env._get_observations()
    return fresh,dict(name=name,before=p.tolist(),after=dst.tolist(),amount=float(np.linalg.norm(dst[:2]-p[:2])))
