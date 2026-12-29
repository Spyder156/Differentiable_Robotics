"""Compare source-trained adapters and the unmodified expert on untouched flow examples."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from adapter import HISTORY, load


def main(root):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    spec=json.loads((root/"protocol.json").read_text());ix=[i for i,r in enumerate(spec["rows"]) if r["split"]=="validation"]
    with np.load(root/"flow_features.npz") as f,np.load(root/"vision_features.npz") as v:
        h=torch.from_numpy(f["hidden"][ix]).float();prior=torch.from_numpy(f["native"][ix,...,:7]).float()
        target=torch.from_numpy(f["target"][ix,...,:7]).float()
        views=torch.from_numpy(v["features"][ix][:,HISTORY]).float()
        q=torch.from_numpy(v["states"][ix][:,HISTORY]).float()
    out={}
    for mode in ("stock","fixed","direct","turn"):
        m=load(root,"fixed" if mode=="stock" else mode)
        tests={"both":None} if mode=="stock" else {"both":None,"mask_front":0,"mask_wrist":1}
        results={}
        with torch.inference_mode():
            for name,stream in tests.items():
                data=views.clone()
                if stream is not None:data[:,:,:,stream,:]=m.mean[stream]
                z=m.mix(data.flatten(0,1),q.flatten(0,1)).reshape(len(ix),4,3,96)
                extra=(h@m.left + m.condition(z[:,:,-1])[:,:,None,:])@m.right
                pred=prior if mode=="stock" else prior+extra
                error=(pred-target).square().mean(-1)
                if mode in ("fixed","stock"):ages=torch.full((len(ix),),8)
                else:
                    first=m.logit(z[:,1],6,mode)>0
                    middle=m.logit(z[:,2],8,mode)>0
                    ages=torch.where(first,6,torch.where(middle,8,10))
                hard=torch.stack([(error[i,0,:age].sum()+error[i,(6,8,10).index(age)+1,:16-age].sum())/16
                                  for i,age in enumerate(ages.tolist())])
                results[name]=dict(full=float(error.mean()),executed=float(hard.mean()),ages=ages.tolist())
        out[mode]=results
    (root/"validation.json").write_text(json.dumps(dict(n=len(ix),scores=out),indent=2)+"\n")


if __name__=="__main__":main(Path(sys.argv[1]))
