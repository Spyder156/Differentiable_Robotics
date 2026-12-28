"""Check the duplicated homogeneous loss and gradients against the original ordered ACT loss."""
from pathlib import Path
import copy
import json
import sys

import numpy as np
import torch
from fit import DualBank, objective


def run(root,data):
    area=root/"joint_fit";sys.path.insert(0,str(root/"inputs"));sys.path.insert(0,str(area/"code"))
    from train_actor import Actor,language,loss
    design=json.loads((data/"design.json").read_text())["splits"]
    src=data.parent;bank=DualBank(src,design["train"][:3]);lang=language(src)
    torch.manual_seed(111);common=Actor().cuda()
    # Include episode starts and masked terminal tails.
    ids=torch.tensor([a+t for a,n in bank.bank.ranges for t in (0,1,9,n-4,n-1)],device="cuda")
    out={}
    for mode in ("raw","ema"):
        core=bank.bank
        raw=core.d["v"];core.d["v"]=bank.ema if mode=="ema"else raw
        one=copy.deepcopy(common);two=copy.deepcopy(common)
        torch.manual_seed(983)
        canonical,per=loss(one,core,ids,lang,True);canonical.backward()
        core.d["v"]=raw
        torch.manual_seed(983)
        observed,per2=objective(two,bank,ids,lang,mode+"_"+mode,True);observed.backward()
        g1=torch.cat([v.grad.flatten()for v in one.parameters()if v.grad is not None])
        g2=torch.cat([v.grad.flatten()for v in two.parameters()if v.grad is not None])
        cosine=float(torch.nn.functional.cosine_similarity(g1,g2,dim=0));delta=float(abs(canonical-observed))
        assert cosine>.995 and delta<.01, (mode,delta,cosine)
        out[mode]=dict(source_rows=len(ids),canonical=float(canonical.detach()),dual=float(observed.detach()),absolute_difference=delta,gradient_cosine=cosine,
                       canonical_action_l1=float(per.detach()),dual_action_l1=float(per2.detach()),relative_gradient_error=float((g1-g2).norm()/g1.norm()))
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
