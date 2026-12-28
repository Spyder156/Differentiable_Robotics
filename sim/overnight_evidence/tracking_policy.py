"""Visual reference memory for an occluded target. The deployed estimator receives photographs and measured robot state."""
import numpy as np
from PIL import Image
from recovery_native import Recovery
from reference_matcher import estimate

def match(src,img):
    im=np.asarray(Image.fromarray(img).resize((256,256),Image.Resampling.BICUBIC))
    r=estimate(src,im,(True,False))
    return np.float32([r["delta"][0],r["delta"][1],r["scale"],r["distance"]])

def observation(matches,states):
    x=np.asarray(matches,np.float32);q=np.asarray(states,np.float32)
    # Relative displacement, observed discrepancy and match quality are task-agnostic.
    candidates=x[:,:2]
    dist=np.array([np.linalg.norm(candidates[i]-candidates[j]) for i,j in [(0,1),(0,2),(1,2)]])
    robot=np.r_[q[1,:3]-q[0,:3],q[2,:3]-q[1,:3],q[:,6:8].reshape(-1)]
    return np.r_[x.reshape(-1),dist,robot].astype(np.float32),candidates

class VisualTracker:
    def __init__(self,weights):
        self.w={k:weights[k] for k in weights.files}
    def choose(self,features,candidates):
        w=self.w
        x=(features-w["mean"])/w["scale"]
        h=np.maximum(0,x@w["w0"].T+w["b0"])
        logits=h@w["w1"].T+w["b1"];a=np.exp(logits-logits.max());a=a/a.sum()
        return a@candidates,a

def select(arm,rx,poses,tracker=None):
    features,candidates=observation(rx,poses)
    if arm=="learned":
        xy,w=tracker.choose(features,candidates)
    else:
        ok=arm=="current" or (arm=="bounded" and np.linalg.norm(candidates[2]-candidates[0])<=.035)
        idx=2 if ok else 0;xy=candidates[idx];w=np.eye(3)[idx]
    return np.r_[xy,0.],w
