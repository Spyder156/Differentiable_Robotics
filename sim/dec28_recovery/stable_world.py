"""Reset both physical destinations to a source-observed tabletop pose before any query."""
from pathlib import Path
import numpy as np
from destination import TwoPlates,PLATES
class StablePlates(TwoPlates):
    def reset_layout(self,g,rep):
        super().reset_layout(g,rep)
        zquat=np.load(self.folder.parent/'reference_pose.npy')
        rng=np.random.default_rng(113988+g);swap=(g+rep)%2
        for i,name in enumerate(PLATES):
            q=self.sim.data.get_joint_qpos(self.joint(name)).copy();q[:2]=np.array([.135,.112*(-1 if (i^swap)==0 else 1)])+rng.uniform(-.016,.016,2)
            q[2:]=zquat[i];self.sim.data.set_joint_qpos(self.joint(name),q);self.sim.data.set_joint_qvel(self.joint(name),np.zeros(6))
        self.refresh()
        for _ in range(16):self.step(np.r_[np.zeros(6),-1])
        self.frames=[];self.states=[];self.actions=[];self.plate=self.body_pose(PLATES[0])[0]
