"""Native physical intervention and teacher labels used outside the policy process."""
import numpy as np
from twin import Twin,MUGS,PLATE
from identity_generate import fingerprint

class World(Twin):
    def rgb(self):
        return self.obs['agentview_image'][::-1,::-1].copy()

    def refresh(self):
        self.sim.forward()
        self.env._update_observables(force=True)
        self.obs=self.env.env._get_observations()

    def joint(self,name):
        return self.objects[name].joints[0]

    def translate(self,name,delta):
        j=self.joint(name);q=self.sim.data.get_joint_qpos(j).copy()
        q[:2]+=delta;self.sim.data.set_joint_qpos(j,q)
        self.sim.data.set_joint_qvel(j,np.zeros(6))
        self.refresh()

    def positions(self):
        return np.stack([self.target(x) for x in MUGS]+[self.body_pose(PLATE)[0]])

    def prefix(self,group,rep,condition):
        self.reset_layout(group,rep)
        point=self.target(self.nominal_name).copy()
        if condition=='empty':point[:2]+=[.078,0.]
        if condition in ('mild','large'):
            rng=np.random.default_rng(283000+group*73+rep*7+int(condition=='large'))
            theta=rng.uniform(-.4,.4)+np.pi*rng.integers(2)
            magnitude=rng.uniform(.002,.044) if condition=='mild' else rng.uniform(.044,.086)
            point[:2]+=magnitude*np.array([np.cos(theta),np.sin(theta)])
        if condition=='orthogonal':point[:2]+=[0.,.055]
        if condition=='diagonal':point[:2]+=[.074,-.074]
        if condition=='near':point[:2]+=[.022,-.017]
        base=[self.body_pose(n)[0][2] for n in MUGS]
        self.record=True;self.approach(point);self.move(point+[0,0,.10],1,5);self.record=False
        rgb,q,a=(np.asarray(x)[-32:] for x in (self.frames,self.states,self.actions))
        digest=fingerprint(self,rgb,q,a)
        measured=dict(lift=(np.array([self.body_pose(n)[0][2] for n in MUGS])-base).tolist(),
                      contact=[bool(self.env.env._check_grasp(self.env.robots[0].gripper,self.objects[n])) for n in MUGS],
                      approach_color=MUGS.index(self.nominal_name),aperture=float(abs(q[-1,-1]-q[-1,-2])))
        return rgb,q,a,digest,measured
