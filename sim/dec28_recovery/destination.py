"""Native two-destination task using independently captured visual goal exemplars."""
from pathlib import Path
import json,sys,os
from hashlib import sha256
from multiprocessing.connection import Client
import numpy as np
from scipy import ndimage
from world import World,MUGS
from twin import task_file
from actor import Actor
PLATES=['plate_1','plate_2']
class TwoPlates(World):
    def __init__(self,folder):
        folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
        target=folder/'two_porcelain_mugs.bddl'
        if not target.exists():
            parent=folder/'template';parent.mkdir(exist_ok=True)
            txt=task_file(parent).read_text().replace('plate_1 - plate','plate_1 plate_2 - plate')
            marker='      (porcelain_mug_init_region'
            txt=txt.replace(marker,'      (second_plate_region (:target living_room_table) (:ranges ((0.105 0.145 0.13 0.17))) (:yaw_rotation ((0.0 0.0))))\n'+marker)
            txt=txt.replace('(On plate_1 living_room_table_plate_init_region)','(On plate_1 living_room_table_plate_init_region)\n    (On plate_2 living_room_table_second_plate_region)')
            target.write_text(txt)
        super().__init__(folder)
        m=self.sim.model
        for j,n in enumerate(PLATES):
            root=self.env.env.obj_body_id[n]
            for i in range(m.ngeom):
                b=int(m.geom_bodyid[i])
                while b!=root and b>0:b=int(m.body_parentid[b])
                if b==root:
                    m.geom_matid[i]=-1;m.geom_rgba[i]=[[.035,.23,.86,1.],[.93,.55,.025,1.]][j]
    def reset_layout(self,g,rep):
        super().reset_layout(g,rep);rng=np.random.default_rng(113988+g);swap=(g+rep)%2
        for i,name in enumerate(PLATES):
            q=self.sim.data.get_joint_qpos(self.joint(name)).copy();q[:2]=np.array([.135,.112*(-1 if (i^swap)==0 else 1)])+rng.uniform(-.016,.016,2)
            self.sim.data.set_joint_qpos(self.joint(name),q);self.sim.data.set_joint_qvel(self.joint(name),np.zeros(6))
        self.refresh()
        for j in range(6):self.step(np.r_[np.zeros(6),-1])
        self.frames=[];self.states=[];self.actions=[];self.plate=self.body_pose(PLATES[0])[0]
    def score(self,mug):return [bool(self.env.env._eval_predicate(['on',MUGS[mug],p])) for p in PLATES]
def chroma(rgb):
    a=np.asarray(rgb,dtype='f')/255;hi=a.max(-1);lo=a.min(-1)
    return (a-lo[...,None])/(hi-lo+.0001)[...,None],(hi-lo)/(hi+.0001)
class GoalCamera:
    def __init__(self,conn,H,z):self.conn=conn;self.H=H;self.z=z
    def set_goal(self,reference):
        n,s=chroma(reference);sat=s>max(np.quantile(s,.55),.4)
        self.reference=np.median(n[sat],axis=0);self.saturation=float(np.median(s[sat]));self.brightness=float(np.median(np.asarray(reference,dtype='f').max(-1)[sat])/255);self.last=None;self.observed=[]
    def send(self,payload):self.frames=np.frombuffer(payload,np.uint8).reshape(-1,128,128,3);self.conn.send(payload)
    def recv(self):
        xyz,conf=self.conn.recv();xyz=np.asarray(xyz);conf=np.asarray(conf)
        for k,im in enumerate(self.frames):
            n,s=chroma(im);mask=(np.linalg.norm(n-self.reference,axis=-1)<.17)&(s>self.saturation-.2)&(im.max(-1)>255*.52*self.brightness);labels,ncomp=ndimage.label(mask)
            if ncomp:
                area=np.bincount(labels.ravel())[1:];j=int(np.argmax(area))+1;yy,xx=np.nonzero(labels==j)
                if len(xx)>=9:
                    pix=np.array([np.median(xx),np.median(yy),1.]);pix[1]=127-pix[1];p=self.H@np.r_[pix[:2]/128.,1.];xy=p[:2]/p[2]
                    if self.last is None or np.linalg.norm(xy-self.last)<.19:self.last=xy
            if self.last is None:raise RuntimeError('Image prompt could not locate a destination in the first camera view')
            xyz[k,2]=np.r_[self.last,self.z];self.observed.append(self.last.copy())
        return xyz.tolist(),conf.tolist()
def prep(root):
    out=root/'destination';src=out/'states';env=TwoPlates(src)
    try:
        states=[]
        for i in range(9):
            env.env.seed(119300+i);np.random.seed(119300+i);env.env.reset();states.append(env.env.get_sim_state().copy())
        np.save(src/'base_states.npy',states)
        env.reset_layout(8,0);rgb=env.rgb();pos=np.array([env.body_pose(n)[0]for n in PLATES]);uv=env.project(pos);uv[:,1]=127-uv[:,1];crops=[]
        for x,y in np.rint(uv).astype(int):crops.append(rgb[max(0,y-11):y+12,max(0,x-11):x+12])
        np.savez_compressed(out/'reference_v2.npz',rgb=rgb,alpha=crops[0],beta=crops[1],reference_pixels=uv)
        print('reference pixels',uv, 'shapes',[x.shape for x in crops])
    finally:env.env.close()
def run(root,gids,index,nshards,stage):
    out=root/'destination';folder=out/stage;folder.mkdir(exist_ok=True);env=TwoPlates(out/'states');raw=Client('/tmp/dec28_adapt_vision.sock',family='AF_UNIX')
    with np.load(out/'table_calibration.npz')as c:sensor=GoalCamera(raw,c['H'],float(c['z']))
    with np.load(out/'reference_v2.npz')as c:refs=[c['alpha'].copy(),c['beta'].copy()]
    actor=Actor(root,'relative',sensor);ix=-1
    try:
        for g in gids:
            for rep in [0,1]:
                for mug in [0,1]:
                    ix+=1
                    if ix%nshards!=index:continue
                    stem=f'g{g:02}_r{rep}_m{mug}';record=folder/(stem+'.json')
                    if record.exists():continue
                    digest=None;records=[]
                    for dest in [0,1]:
                        sensor.set_goal(refs[dest]);rgb,q,prev,check,initial=env.prefix(g,rep,'empty' if (rep+g)%2 else 'nominal')
                        if digest is None:digest=check
                        elif digest!=check:raise ValueError('Destination queries changed the pre-action physics or rendered observations')
                        actor.start(rgb,q[-1],prev[-1],mug,True);imgs=[rgb[-1]];acts=[];diag=[]
                        for t in range(actor.duration):
                            im=env.rgb();cmd=actor.step(im,env.state(),t);acts.append(cmd.copy())
                            if t in [0,42,108,150,196]:diag.append(float(np.linalg.norm(actor.plate[:2]-env.body_pose(PLATES[dest])[0][:2])*1000))
                            env.step(cmd)
                            if (t+1)%16==0 or t+1==actor.duration:imgs.append(env.rgb())
                        native=env.score(mug);records.append(dict(destination=dest,on_plates=native,estimate_error_mm=diag,goal_image_sha=sha256(refs[dest].tobytes()).hexdigest()))
                        np.savez_compressed(folder/(stem+f'_d{dest}.npz'),rgb=imgs,action=acts,plate_predictions=sensor.observed)
                    record.write_text(json.dumps(dict(group=g,rep=rep,mug=mug,digest=digest,initial=initial,destinations=records)));print(stem,[x['on_plates']for x in records],flush=True)
    finally:raw.close();env.env.close()
if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='prepare':prep(root)
    else:run(root,list(map(int,sys.argv[3].split(','))),int(sys.argv[4]),int(sys.argv[5]),sys.argv[2])
