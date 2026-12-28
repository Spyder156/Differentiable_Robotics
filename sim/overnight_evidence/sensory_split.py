"""Hold the entire robot history fixed while swapping true cameras, and vice versa, on aligned motions."""
import json
import numpy as np
import torch
from bank import R,Bank
from observer import Observer
from train import savejson
from report import diff

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    out=R/"sensory_split";out.mkdir(exist_ok=True)
    for split in ("newlayout","newtask"):
        b=Bank(split,"cuda");p=[]
        for group,gg in b.groups.items():
            a=next(i for i in gg if b.rows[i]["mode"]=="nominal")
            for k in gg:
                if a!=k:p.append([a,k])
        pp=np.array(p);aa,cc=pp.T
        common=np.minimum(np.minimum(b.lengths[cc],b.lengths[aa])-1,b.time(aa,"decision"))
        for i,j,e in zip(aa,cc,common):
            assert np.array_equal(b.ticks[i,:e+1],b.ticks[j,:e+1])
        y=b.outcomes[cc,b.targets[cc]]-b.outcomes[aa,b.targets[aa]]
        task=np.array([b.rows[i]["task_name"] for i in cc]);mode=np.array([b.rows[i]["mode"] for i in cc])
        checks={};score_arrays={}
        for method in ("prefix_all","causal_all"):
            per_seed=[]
            for seed in (11,22,33):
                ck=torch.load(R/"models"/(method+"_s"+str(seed)+".pt"),map_location="cpu",weights_only=True)
                net=Observer(method).cuda().eval();net.load_state_dict(ck["state"]);z=[]
                for start in range(0,len(p),42):
                    sl=slice(start,start+42);a,_=b.batch(aa[sl],common[sl]);c,_=b.batch(cc[sl],common[sl])
                    # Command, task query, absolute control indices and token positions are shared before splicing.
                    for i in (2,3,4,5,6):assert torch.equal(a[i],c[i]),(split,method,i)
                    scores=[]
                    for camera,robot in ((a,a),(c,a),(a,c),(c,c)):
                        inputs=(camera[0],robot[1],*a[2:])
                        with torch.autocast("cuda",torch.bfloat16):pred=net(*inputs)[0][:,0]
                        scores.append(pred.float().sigmoid().cpu().numpy())
                    z.append(np.stack(scores,1))
                per_seed.append(np.concatenate(z))
            s=np.mean(per_seed,0);score_arrays[method]=s
            checks[method]={}
            zero=s[:,0]*0+.5
            gap=dict(vision_with_nominal_robot=s[:,1]-s[:,0],vision_with_perturbed_robot=s[:,3]-s[:,2],
                     state_with_nominal_cameras=s[:,2]-s[:,0],state_with_perturbed_cameras=s[:,3]-s[:,1],
                     natural=s[:,3]-s[:,0])
            for subset,mask in (("all",y!=0),("hidden",(y!=0)&np.isin(mode,["slick","slip"])),("offset",(y!=0)&np.isin(mode,["offset_near","offset_far"]))):
                checks[method][subset]={}
                for k,v in gap.items():
                    w=np.where(np.abs(v)<1e-6,.5,(v*y>0).astype(float))
                    checks[method][subset][k]=diff(w[mask],zero[mask],task[mask])
                vis=.5*(gap["vision_with_nominal_robot"]+gap["vision_with_perturbed_robot"])
                pro=.5*(gap["state_with_nominal_cameras"]+gap["state_with_perturbed_cameras"])
                assert np.allclose(vis+pro,gap["natural"],atol=1e-6)
                if mask.any():checks[method][subset]["signed_probability_gap_components"]=dict(vision=float(np.mean((vis*y)[mask])),robot=float(np.mean((pro*y)[mask])),natural=float(np.mean((gap["natural"]*y)[mask])))
        np.savez_compressed(out/(split+".npz"),nominal=[b.rows[i]["id"] for i in aa],perturbed=[b.rows[j]["id"] for j in cc],y_difference=y,task=task,mode=mode,**score_arrays)
        savejson(out/(split+".json"),dict(total=len(y),eligible=int((y!=0).sum()),methods=checks))
    (R/"sensory_split.complete").touch()

if __name__=="__main__":main()
