"""Native LIBERO mug-on-plate controller and physical counterfactual branches (sim venv)."""
import os
import sys
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("PYOPENGL_PLATFORM","egl")
os.environ.setdefault("LIBERO_CONFIG_PATH","/workspace/sim/cfg")
sys.path.insert(0,"/workspace/sim/LIBERO")
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import transform_utils as tf

TASK = "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate"
MUG = "porcelain_mug_1"
PLATE = "plate_1"


class MugTask:
    def __init__(self):
        suite = benchmark.get_benchmark_dict()['libero_90']()
        ix = next(i for i in range(suite.n_tasks) if suite.get_task(i).name == TASK)
        task = suite.get_task(ix)
        self.initial = suite.get_task_init_states(ix)
        self.env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'),task.problem_folder,task.bddl_file),
                                      camera_names=['agentview'],camera_heights=128,camera_widths=128,hard_reset=False)
        self.env.reset()
        self.sim = self.env.sim
        self.objects = self.env.env.objects_dict
        self.obs = None
        self.frames = []
        self.actions = []
        self.states = []
        self.step_count = 0
        self.record = False
        self.terminal = False
        self.debug = False
        self.local = np.array([-.052,0.,.067])

    def body_pose(self,name):
        idx=self.env.env.obj_body_id[name]
        return self.sim.data.body_xpos[idx].copy(),self.sim.data.body_xmat[idx].reshape(3,3).copy()

    def grasp_target(self):
        pos,rot=self.body_pose(MUG)
        return pos+rot@self.local

    def held(self):
        return bool(self.env.env._check_grasp(self.env.robots[0].gripper,self.objects[MUG]))

    def state(self):
        return np.r_[self.obs['robot0_eef_pos'],tf.quat2axisangle(self.obs['robot0_eef_quat']),
                     self.obs['robot0_gripper_qpos']].astype('float32')

    def reset(self,init):
        self.env.seed(0)
        self.env.reset()
        self.obs=self.env.set_init_state(self.initial[init])
        self.frames=[];self.actions=[];self.states=[]
        self.record=False;self.terminal=False;self.step_count=0
        for _ in range(10):self.step(np.array([0,0,0,0,0,0,-1.]))
        self.mug0=self.body_pose(MUG)[0]
        self.nominal=self.grasp_target()
        self.plate=self.body_pose(PLATE)[0]
        self.z0=self.mug0[2]

    def step(self,a):
        self.obs,_,done,_=self.env.step(a.tolist());self.step_count+=1
        self.terminal=self.terminal or bool(done)
        if self.record:
            self.actions.append(a.copy())
            self.states.append(self.state())
            self.frames.append(np.ascontiguousarray(self.obs['agentview_image'][::-1,::-1]))

    def move(self,target,grip,n):
        for _ in range(n):
            pos=self.obs['robot0_eef_pos']
            cmd=np.clip((target-pos)*12.,-1.,1.)
            self.step(np.r_[cmd,0.,0.,0.,grip])
        if self.debug:
            print('move',n,grip,'goal',target.round(3),'eef',self.state()[:3].round(3),'mug',self.body_pose(MUG)[0].round(3),'held',self.held(),'finger',self.state()[-2:].round(3),'success',self.terminal,flush=True)

    def perturb(self,offset):
        joint=self.objects[MUG].joints[0]
        q=self.sim.data.get_joint_qpos(joint).copy()
        q[:2]+=offset
        self.sim.data.set_joint_qpos(joint,q)
        self.sim.forward()
        self.env._update_observables(force=True)
        self.obs=self.env.env._get_observations()

    def approach(self,point):
        self.move(point+[0,0,.13],-1,36)
        self.move(point,-1,22)
        self.move(point,1,14)

    def prefix(self,init,offset,lift_steps=5):
        self.reset(init);self.perturb(offset)
        self.record=True
        self.approach(self.nominal)
        self.move(self.nominal+[0,0,.10],1,lift_steps)
        self.record=False
        return (np.asarray(self.frames,dtype='uint8'),np.asarray(self.states),np.asarray(self.actions,dtype='float32'))

    def finish(self,replan,retry_xy=None,before_reacquire=None):
        if replan:
            if before_reacquire is not None:
                point=self.nominal.copy()
            else:
                point=self.grasp_target() if retry_xy is None else np.r_[retry_xy,self.nominal[2]]
            point[2]=self.nominal[2]
            # Put down any partially lifted mug before opening and reacquiring it.
            self.move(np.r_[self.obs['robot0_eef_pos'][:2],self.nominal[2]+.005],1,10)
            self.move(self.obs['robot0_eef_pos'].copy(),-1,8)
            recording=self.record
            if before_reacquire is not None:
                self.record=True
            self.move(self.obs['robot0_eef_pos']+[0,0,.13],-1,16)
            self.record=recording
            if before_reacquire is not None:
                viewed=np.stack(self.frames[-8:])
                measured=np.asarray(before_reacquire(viewed),dtype=float)
                if measured.shape!=(2,) or not np.isfinite(measured).all():
                    raise ValueError('Fresh-view localizer must return finite world XY')
                point[:2]=measured
            self.approach(point)
        else:
            point=self.nominal
        self.move(point+[0,0,.16],1,24)
        # Account for the calibrated offset from this grasp site to the mug body.
        dest=np.r_[self.plate[:2]+self.nominal[:2]-self.mug0[:2],point[2]+.16]
        self.move(dest,1,42)
        self.move(np.r_[dest[:2],self.nominal[2]+.027],1,22)
        self.move(np.r_[dest[:2],self.nominal[2]+.027],-1,10)
        self.move(dest,-1,17)
        return bool(self.env.check_success())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--init',type=int,default=0);p.add_argument('--offset',type=float,nargs=2,default=(0,0))
    p.add_argument('--local',type=float,nargs=3,default=(-.052,0,.067))
    args=p.parse_args()
    env=MugTask();env.local=np.array(args.local);env.debug=True
    for replan in [False,True]:
        env.prefix(args.init,args.offset)
        print('scene',env.body_pose(MUG),env.plate,'num_inits',len(env.initial),flush=True)
        print('RESULT',replan,env.finish(replan),flush=True)
    env.env.close()
