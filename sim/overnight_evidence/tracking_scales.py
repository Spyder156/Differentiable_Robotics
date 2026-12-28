"""Report all localization errors alongside the registered actuator's 180 mm correction radius."""
import json
import numpy as np
from tracking_fit import R,D,read_data,stats
from tracking_policy import VisualTracker
from train import savejson

def main():
    with np.load(D/"tracker.npz") as f:net=VisualTracker(f)
    result={}
    for split in ("train","validation"):
        x,c,y,task=read_data(split);names=[]
        for p in sorted((D/"fit"/split).glob("*.npz")):
            with np.load(p) as f:
                if "eligible" in f.files and not bool(f["eligible"]):continue
                names.append(str(f["mode"]))
        ms=np.array(names);rad=np.linalg.norm(y,axis=1);learn=np.array([net.choose(xx,cc)[0] for xx,cc in zip(x,c)])
        pred={"current":c[:,2],"initial":c[:,0],"bounded":np.where((np.linalg.norm(c[:,2]-c[:,0],axis=1)<=.035)[:,None],c[:,2],c[:,0]),"learned":learn}
        groups={"all":np.ones(len(x),bool),"within_180mm":rad<=.18,"over_180mm":rad>.18,"all_except_force_pulse":ms!="slip"}
        groups.update({m:ms==m for m in sorted(set(ms))})
        result[split]={}
        for name,ok in groups.items():
            if not ok.any():continue
            result[split][name]=dict(n=int(ok.sum()),beyond_1m=int((rad[ok]>1).sum()),
                 true_displacement_mm=np.quantile(rad[ok]*1000,[.1,.5,.9]).tolist(),
                 methods={k:stats(v[ok],y[ok],task[ok]) for k,v in pred.items()})
    savejson(D/"localization_scale.json",result)
if __name__=="__main__":main()
