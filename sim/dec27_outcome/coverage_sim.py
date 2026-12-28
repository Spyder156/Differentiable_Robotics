from pathlib import Path
import sys,json
import numpy as np
from twin import Twin,MUGS
from identity_generate import fingerprint
class Scene(Twin):
    def prefix(self,g,rep,xy):
        self.reset_layout(g,rep)
        z=np.array([self.body_pose(n)[0][2]for n in MUGS])
        point=self.nominal+np.r_[xy,0.]
        self.record=True;self.approach(point);self.move(point+[0,0,.1],1,5);self.record=False
        im,q,a=[np.asarray(v)[-32:]for v in (self.frames,self.states,self.actions)]
        return im,q,a,fingerprint(self,im,q,a),np.array([self.body_pose(n)[0][2]for n in MUGS])-z
def schedule(split):
    if split=='test':
        for g in range(8):
            for rep in range(4):
                for name,xy in [('nominal',[0,0]),('orthogonal',[0,.05]),('far_diagonal',[.1/np.sqrt(2)]*2)]:yield g,rep,name,np.array(xy)
    else:
        for g in (range(10) if split=='train' else range(30,34)):
            for rep in range(4):
                for mi in range(2):
                    rng=np.random.default_rng(891011+100*g+10*rep+mi);theta=rng.uniform(-np.pi/9,np.pi/9)+np.pi*rng.integers(2);mag=rng.uniform(.0425*mi,.0425*(mi+1))
                    yield g,rep,['near','large'][mi],mag*np.array([np.cos(theta),np.sin(theta)])
def main():
    out=Path(sys.argv[1]);ident=Path(sys.argv[2]);shard=sys.argv[3];out.mkdir(exist_ok=True)
    if shard=='init':
        env=Scene(out)
        try:
            states=[]
            for j in range(8):
                env.env.seed(98100+j);np.random.seed(98100+j);env.env.reset();states.append(env.env.get_sim_state().copy())
            np.save(out/'base_states.npy',states)
        finally:env.env.close()
        return
    split=sys.argv[4];env=Scene(out if split=='test' else ident);dst=out/split;dst.mkdir(exist_ok=True)
    try:
        for i,(g,rep,name,xy) in enumerate(schedule(split)):
            if i%4!=int(shard):continue
            stem=f'n{g:02}_r{rep}_{name}';p=dst/(stem+'.json')
            if p.exists():continue
            im,q,a,d,z=env.prefix(g,rep,xy)
            with (dst/(stem+'.part')).open('wb') as f:np.savez_compressed(f,rgb=im,proprio=q,prev_action=a)
            (dst/(stem+'.part')).replace(dst/(stem+'.npz'))
            rewards=[];terminal=[]
            for goal in (None,*MUGS):
                if env.prefix(g,rep,xy)[3]!=d:raise RuntimeError('Physics replay mismatch '+stem)
                rewards.append(env.execute(goal));terminal.append(env.obs['agentview_image'][::-1,::-1].copy())
            np.savez_compressed(dst/(stem+'_terminal.npz'),rgb=terminal)
            tmp=p.with_suffix('.json.part');tmp.write_text(json.dumps(dict(group=g,rep=rep,condition=name,offset=xy.tolist(),lift_m=z.tolist(),aperture=float(abs(q[-1,-2]-q[-1,-1])),digest=d,success=rewards)));tmp.replace(p)
    finally:env.env.close()
if __name__=='__main__':main()
