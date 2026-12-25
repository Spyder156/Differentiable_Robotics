"""Check every candidate loss against tick-by-tick replay from the same canonical history."""
import argparse
from copy import copy
import json
from pathlib import Path
import numpy as np
import torch
from cost_curve import curves,observed,reference_histories
from dense_model import BLOCK,FIRST,LAST,DenseModel
from dense_train import checksum,setup
from multichunk import DestinationController
from train import read_episodes


@torch.inference_mode()
def run(action,study):
    torch.set_float32_matmul_precision('highest');base,pol,dec,norm=setup(action);meta=json.loads((action/'cache/manifest.json').read_text());eps=read_episodes(action/'cache',meta['splits']['validation'][:4],min_length=20);reference_histories(eps,base,pol);basepath=action/'models/geometry_s11.pt';records=[]
    for r,(e,desired) in enumerate(zip(eps,[0,40,100,160])):
        offset=min(desired,BLOCK*((len(e['z'])-BLOCK)//BLOCK));z,q,a,h=observed(base,[e]);pred=curves(base,pol,dec,[e],[offset],h[:,offset:offset+BLOCK],norm,True)[0].cpu().numpy();controller=DestinationController(basepath,schedule='fixed10');controller.reset(e['task']);previous=torch.zeros_like(e['a'][0]);zero=previous.clone()
        for t in range(offset):controller.step(e['z'][t],e['q'][t],previous,force_start=t%10==0);previous=e['a'][t]
        measured=[]
        for cut in range(FIRST,LAST+1):
            stream=copy(controller);stream.memory=list(controller.memory);stream.frames=list(controller.frames);stream.local=list(controller.local);cost=[]
            for u in range(BLOCK):
                t=offset+u;p=e['a'][t-1] if t else zero;y,_=stream.step(e['z'][t],e['q'][t],p,force_start=u in (0,cut));truth=(e['a'][t]-norm['a_mean'])/norm['a_std'];cost.append(float((truth-y).abs().mean()))
            measured.append(np.mean(cost))
        discrepancy=float(np.max(abs(pred-np.array(measured))));records.append(dict(episode=e['id'],offset=offset,vectorized=pred.tolist(),streaming=measured,maximum_absolute_discrepancy=discrepancy));assert discrepancy<2.e-4,records[-1]
    # The temporal mixer and cut score cannot read counterfactual future camera or robot state.
    net=DenseModel().cuda().eval();ck=study/'models/isolation/geometry_s11.pt';net.load_state_dict(torch.load(ck,weights_only=True,map_location='cuda')['net']);z,q,a,h=observed(net,[eps[0]]);p=torch.cat([torch.zeros_like(a[:,:1]),a[:,:-1]],1);alter=z.clone();alter[:,41:]=10*torch.randn_like(alter[:,41:]);q2=q.clone();q2[:,41:]=torch.randn_like(q2[:,41:]);p2=p.clone();p2[:,41:]=torch.randn_like(p2[:,41:]);h2,_=net.sequence(alter,q2,p2);before=net.scores(h,'geometry');after=net.scores(h2,'geometry');leak=float((before[:,:41]-after[:,:41]).abs().max());assert leak<1.e-5
    result=dict(tested_candidates=11*len(records),canonical_motor=checksum(basepath),router=checksum(ck),future_perturbation_maximum_prior_score_error=leak,records=records);(study/'parity.json').write_text(json.dumps(result,indent=2));print('oracle parity',max(r['maximum_absolute_discrepancy'] for r in records),'prefix invariance',leak,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action_root',type=Path);p.add_argument('study',type=Path);a=p.parse_args();run(a.action_root,a.study)
