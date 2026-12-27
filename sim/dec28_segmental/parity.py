"""Compare the deployed runner with the batched training graph on real demonstration inputs."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from native import Runner
from model import CONTEXT,MAX,TICKS,Segmental,online_starts


class Observations:
    def __init__(self,words,mask,task):
        self.words=words;self.wordmask=mask;self.t=task

    def task_id(self,_):
        return self.t

    def vision_batch(self,items):
        return torch.as_tensor(np.stack(items),device='cuda',dtype=torch.float32)

    def from_raw(self,x,native=True):
        return x


@torch.no_grad()
def main(root,base,text_file,encoder_code):
    sys.path.insert(0,str(encoder_code));from straight_model import VisualEncoder
    labels=json.loads((base/'design.json').read_text())['splits']['validation']
    row=labels[0];result={}
    with np.load(base/'episodes'/row['file']) as d:x,q,ctrl=[d[k] for k in ('raw','q','a')]
    with np.load(text_file) as d:
        words=torch.as_tensor(d['tokens'],device='cuda',dtype=torch.float32);mask=torch.as_tensor(d['mask'],device='cuda').bool()
    link=Observations(words,mask,row['task'])
    ix=17+np.arange(CONTEXT+TICKS)
    for kind in ('fixed','direct','signed'):
        ck=torch.load(root/(kind+'_11.pt'),map_location='cuda',weights_only=True)
        net=Segmental(VisualEncoder(False),ck['lang_dim']).cuda().eval();net.load_state_dict(ck['weights']);stats=ck['stats']
        runner=Runner(net,stats,kind,link,link,'')
        inputs=torch.as_tensor(x[ix],device='cuda',dtype=torch.float32)
        qc=(torch.as_tensor(q[ix],device='cuda')-stats['qm'])/stats['qs']
        pa=(torch.as_tensor(ctrl[ix-1],device='cuda')-stats['am'])/stats['as']
        text=words[row['task']][mask[row['task']]].mean(0)
        motor,haz,_=net.outputs(inputs[None],qc[None],pa[None],text[None],kind)
        expected=online_starts(haz[0].sigmoid().cpu().numpy(),kind)
        # Feed the four actual previous observations; the same vector enters the training GRU.
        vi=net.view(net.encoder(inputs[:CONTEXT]).flatten(-2))
        runner.past.extend(torch.cat((vi,qc[:CONTEXT],pa[:CONTEXT],runner.lang[None].expand(CONTEXT,-1)),1).unbind())
        err=[]
        for j,t in enumerate(ix[CONTEXT:]):
            runner.prev=ctrl[t-1]
            action=runner.action(j,dict(img=x[t],state=q[t]))
            start=max(k for k in expected if k<=j)
            ref=(motor[0,start,j-start]*stats['as']+stats['am']).cpu().numpy()
            ref[:6]=np.clip(ref[:6],-1,1);ref[6]=1 if ref[6]>0 else -1
            err.append(np.abs(action-ref).max())
        gap=float(np.max(np.abs(haz[0].sigmoid().cpu().numpy()[4:]-np.array(runner.p)[4:])))
        if runner.cuts!=expected or max(err)>1e-4 or gap>1e-4:raise ValueError((kind,expected,runner.cuts,max(err),gap))
        result[kind]=dict(cuts=expected,command_max_abs=float(max(err)),eligible_hazard_max_abs=gap)
    (root/'native_parity.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
