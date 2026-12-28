"""Separate physical supervision of the prediction head from updating the original visual tail."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from material_fit import Examples,single_step,score,N,SEEDS,WEIGHTS
from material_model import Transport,VisualTail
from material_audit import sample
from streams import FrameReader,write,digest,wait

def fit(root):
    mat=root/"results/material";out=mat/"attribution";out.mkdir(exist_ok=True);models=out/"models";models.mkdir(exist_ok=True)
    wait(mat/"frozen.json");plan=out/"protocol.json"
    spec=dict(reason="The first physically supervised field improved held-out EPE and lowered visual forecasting R2. This added comparison tests which changes require a trainable camera, using the already-inspected material cohort; association is supplementary.",original=digest(mat/"training_lock.json"),arm="same measured_transport objective, frozen actual last camera block and projections, trainable identical world and actuator heads",seeds=list(SEEDS),steps=N,weights=WEIGHTS,code=digest(Path(__file__)))
    if plan.exists():assert json.loads(plan.read_text())==spec
    else:write(plan,spec)
    ds=Examples(root);reader=FrameReader(root)
    for seed in SEEDS:
        tag="frozen_measured_"+str(seed);rec=models/(tag+".json")
        if rec.exists():continue
        torch.manual_seed(seed);net=Transport().cuda();view=VisualTail(copy.deepcopy(reader)).cuda()
        for p in view.parameters():p.requires_grad_(False)
        optim=torch.optim.AdamW([dict(params=view.parameters(),lr=0.),dict(params=net.parameters(),lr=.00035)],weight_decay=.008)
        rng=np.random.default_rng(77100+seed);best=float("inf");history=[];audit={};start=time.monotonic()
        for st in range(1,N+1):
            loss,_=single_step(view,net,ds,"measured_transport","train",rng,6,True);optim.zero_grad(set_to_none=True);loss.backward()
            if st==2:
                assert all(p.grad is None for p in view.parameters());audit=dict(transformer_l2=0.,flow_l2=float(sum(p.grad.float().square().sum() for p in net.flow.parameters() if p.grad is not None).sqrt()))
            torch.nn.utils.clip_grad_norm_(list(view.parameters())+list(net.parameters()),2);optim.step()
            if st not in (1,200,600,1000,N):continue
            v=score(view,net,ds,"measured_transport","calibration");history.append(dict(step=st,metrics=v,sec=time.monotonic()-start))
            if v["source_criterion"]<best:
                best=v["source_criterion"];chosen=st;ck=models/(tag+".pt");tmp=ck.with_suffix(".partial");torch.save(dict(seed=seed,step=st,transport={k:q.cpu() for k,q in net.state_dict().items()},camera_source=digest(root/"core/encoder_v1c_step6000.pt")),tmp);tmp.replace(ck)
            print(tag,st,round(best,4),flush=True)
        write(rec,dict(history=history,step=chosen,sha=digest(ck),gradients=audit))
    write(out/"source_lock.json",dict(weights={str(s):digest(models/f"frozen_measured_{s}.pt") for s in SEEDS},protocol=digest(plan)))
    for s in SEEDS:
        tag="frozen_measured_"+str(s);dst=out/(tag+".npz")
        if dst.exists():continue
        ck=torch.load(models/(tag+".pt"),map_location="cuda",weights_only=True);view=VisualTail(reader);net=Transport().cuda();net.load_state_dict(ck["transport"])
        allrows={}
        for part in ("calibration","newlayout","newtask"):
            for k in ds.groups["surface",part]:
                v=sample(ds.items[k],view,net,"measured_transport")
                for n,q in v["stats"].items():allrows[k+"_"+n]=q
        np.savez_compressed(dst,**allrows)
    write(out/"complete.json",dict(files={str(s):digest(out/f"frozen_measured_{s}.npz") for s in SEEDS},source=digest(out/"source_lock.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);fit(a.root)
