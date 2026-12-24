"""Matched-physics, two-instruction recovery instrument derived from a LIBERO scene."""
from pathlib import Path
import os
import sys
import numpy as np

from native import MugTask, MUG, PLATE, TASK
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix

MUGS = (MUG, 'porcelain_mug_2')
GOALS = ('put the white mug on the plate','put the red mug on the plate')
LOCAL = np.array([-.052,0.,.067])


def task_file(folder):
    src=Path(get_libero_path('bddl_files'))/'libero_90'/(TASK+'.bddl')
    text=src.read_text().replace('porcelain_mug_1 - porcelain_mug','porcelain_mug_1 porcelain_mug_2 - porcelain_mug')
    text=text.replace('red_coffee_mug_1 - red_coffee_mug','').replace('red_coffee_mug_1','porcelain_mug_2')
    out=folder/'two_porcelain_mugs.bddl'
    if not out.exists():
        tmp=out.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(text);tmp.replace(out)
    return out


class Twin(MugTask):
    def __init__(self,folder):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.env=OffScreenRenderEnv(bddl_file_name=str(task_file(self.folder)),camera_names=['agentview'],
                                     camera_heights=128,camera_widths=128,hard_reset=False)
        self.env.reset()
        self.sim=self.env.sim;self.objects=self.env.env.objects_dict
        self.frames=[];self.states=[];self.actions=[];self.kps=[];self.record=False;self.debug=False
        self.local=LOCAL.copy()
        m=self.sim.model
        root=self.env.env.obj_body_id[MUGS[1]]
        for i in range(m.ngeom):
            b=int(m.geom_bodyid[i])
            while b!=root and b>0:b=int(m.body_parentid[b])
            if b==root:
                m.geom_matid[i]=-1
                m.geom_rgba[i]=[.69,.035,.045,1]
        self.camera=get_camera_transform_matrix(self.sim,'agentview',128,128)

    def target(self,name):
        p,r=self.body_pose(name)
        return p+r@self.local

    def project(self,points):
        q=np.c_[points,np.ones(len(points))]@self.camera.T
        return (127-q[:,:2]/q[:,2:3]).astype('float32')

    def step(self,a):
        super().step(a)
        if self.record:
            pts=[self.target(name) for name in MUGS]+[self.obs['robot0_eef_pos']]
            self.kps.append(self.project(np.stack(pts)))

    def reset_layout(self,init,rep):
        self.record=False; self.terminal=False;self.step_count=0
        self.env.seed(3100+init);np.random.seed(3100+init)
        self.env.reset()
        # Immutable canonical native start states; both physical twins share the same free-joint configuration.
        self.obs=self.env.set_init_state(np.load(self.folder/'base_states.npy')[init])
        m=self.sim
        joints=[self.objects[x].joints[0] for x in MUGS]
        initial=[m.data.get_joint_qpos(j).copy() for j in joints]
        # Assign colors to two physical slots. The underlying mug shape is the same.
        swap=bool(rep%2);slot=int(rep//2)%2
        rng=np.random.default_rng(77200+init*19+rep//4)
        source=[q.copy() for q in initial]
        for q in source:q[:2]+=rng.uniform(-.013,.013,2)
        for j,idx in zip(joints,[int(swap),1-int(swap)]):
            q=source[idx].copy();q[3:]=source[0][3:]
            m.data.set_joint_qpos(j,q)
        m.forward()
        self.env._update_observables(force=True)
        self.obs=self.env.env._get_observations()
        for _ in range(10):self.step(np.r_[np.zeros(6),-1])
        self.nominal_name=MUGS[slot ^ int(swap)]
        self.nominal=self.target(self.nominal_name)
        self.mug0=self.body_pose(self.nominal_name)[0];self.z0=self.mug0[2]
        self.plate=self.body_pose(PLATE)[0]
        self.frames=[];self.states=[];self.actions=[];self.kps=[]

    def history(self,init,rep):
        self.reset_layout(init,rep)
        self.record=True
        self.approach(self.nominal)
        self.move(self.nominal+[0,0,.10],1,5)
        self.record=False
        return tuple(np.asarray(a)[-32:] for a in (self.frames,self.states,self.actions,self.kps))

    def success(self,name):
        return bool(self.env.env._eval_predicate(['on',name,PLATE]))

    def execute(self,chosen=None,override_xy=None):
        # None keeps transporting the mug under the original plan. A refresh selects the instructed mug.
        moving=self.nominal_name
        point=self.nominal.copy()
        if chosen is not None:
            self.move(np.r_[self.obs['robot0_eef_pos'][:2],point[2]+.006],1,12)
            self.move(self.obs['robot0_eef_pos'].copy(),-1,9)
            self.move(self.obs['robot0_eef_pos']+[0,0,.15],-1,20)
            moving=chosen;point=self.target(moving)
            if override_xy is not None:point[:2]=override_xy
            self.approach(point)
        self.move(point+[0,0,.15],1,26)
        dest=np.r_[self.plate[:2]+self.nominal[:2]-self.mug0[:2],self.nominal[2]+.16]
        self.move(dest,1,42)
        self.move(np.r_[dest[:2],self.nominal[2]+.027],1,22)
        self.move(np.r_[dest[:2],self.nominal[2]+.027],-1,10)
        self.move(dest,-1,17)
        return [self.success(n) for n in MUGS]

    def initialize(self):
        # Generate the native randomized layouts once. Never derive splits from outcomes.
        states=[]
        for init in range(50):
            self.env.seed(3100+init);np.random.seed(3100+init)
            self.env.reset()
            states.append(self.env.get_sim_state().copy())
        np.save(self.folder/'base_states.npy',np.stack(states))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--init',action='store_true')
    a=p.parse_args();env=Twin(a.folder)
    if a.init:env.initialize()
    try:
        for rep in range(4):
            for name in (None,*MUGS):
                rgb,p,ac,kp=env.history(0,rep)
                contact=[env.env.env._check_grasp(env.env.robots[0].gripper,env.objects[x]) for x in MUGS]
                out=env.execute(name)
                print(rep,env.nominal_name,contact,name,out,flush=True)
    finally:env.env.close()
