from pathlib import Path
import sys,json
import numpy as np
from identity_generate import fingerprint
from twin import Twin,MUGS,PLATE
class NewScene(Twin):
    def prefix(self,g,rep,condition):
        self.reset_layout(g,rep)
        if condition=='wide':
            poses=[self.sim.data.get_joint_qpos(self.objects[n].joints[0]).copy() for n in MUGS]
            axis=poses[1][:2]-poses[0][:2];axis/=np.linalg.norm(axis)
            for i,n in enumerate(MUGS):
                q=poses[i];q[:2]+=(2*i-1)*.02*axis;self.sim.data.set_joint_qpos(self.objects[n].joints[0],q)
            self.sim.forward();self.env._update_observables(force=True);self.obs=self.env.env._get_observations()
            for _ in range(10):self.step(np.r_[np.zeros(6),-1])
            self.nominal=self.target(self.nominal_name);self.mug0=self.body_pose(self.nominal_name)[0];self.z0=self.mug0[2]
        start=[self.body_pose(n)[0].copy() for n in MUGS]
        grasp=self.nominal.copy()
        if condition=='offset':grasp[0]+=.078
        self.record=True;self.approach(grasp);self.move(grasp+[0,0,.10],1,5);self.record=False
        rgb,q,a=[np.asarray(v)[-32:] for v in (self.frames,self.states,self.actions)]
        return rgb,q,a,fingerprint(self,rgb,q,a),np.subtract([self.body_pose(n)[0] for n in MUGS],start)[:,2]
def main():
    root=Path(sys.argv[1]);shard=sys.argv[2];root.mkdir(parents=True,exist_ok=True);env=NewScene(root)
    try:
        if shard=='init':
            if (root/'base_states.npy').exists():return
            states=[]
            for i in range(8):
                env.env.seed(97100+i);np.random.seed(97100+i);env.env.reset();states.append(env.env.get_sim_state().copy())
            with (root/'base.part').open('wb') as f:np.save(f,states)
            (root/'base.part').replace(root/'base_states.npy');return
        out=root/'prefixes';out.mkdir(exist_ok=True)
        for g in range(8):
            for rep in range(4):
                for ci,c in enumerate(['nominal','wide','offset']):
                    if (12*g+3*rep+ci)%3!=int(shard):continue
                    key=f'n{g:02}_r{rep}_{c}';jr=out/(key+'.json')
                    if jr.exists():continue
                    rgb,q,a,d,dh=env.prefix(g,rep,c)
                    with (out/(key+'.part')).open('wb') as f:np.savez_compressed(f,rgb=rgb,proprio=q,prev_action=a)
                    (out/(key+'.part')).replace(out/(key+'.npz'))
                    outcomes=[];frames=[]
                    for action in (None,*MUGS):
                        _,_,_,d2,_=env.prefix(g,rep,c)
                        if d!=d2:raise ValueError('Native start mismatch '+key)
                        outcomes.append(env.execute(action))
                        frames.append(env.obs['agentview_image'][::-1,::-1].copy())
                    np.savez_compressed(out/(key+'_terminal.npz'),rgb=frames)
                    tmp=jr.with_suffix('.json.part');tmp.write_text(json.dumps(dict(digest=d,group=g,rep=rep,condition=c,success=outcomes,lift_m=dh.tolist(),aperture=float(abs(q[-1,6]-q[-1,7])))));tmp.replace(jr)
    finally:env.env.close()
if __name__=='__main__':main()
