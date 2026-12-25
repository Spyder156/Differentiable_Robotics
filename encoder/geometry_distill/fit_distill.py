"""Train smaller causal students to express a frozen direct gate as turns, and vice versa."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from importlib.util import find_spec
import sys
sys.path.insert(0,str(Path(find_spec('multichunk').origin).parent))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cost_curve import reference_histories
from dense_model import BLOCK,FIRST,LAST,choose,probabilities,stopping_loss
from dense_train import calibrate,checksum,common_costs,setup
from fit_router import add_visual,block_scores,context
from metric_router import BoundaryRouter,RawProjection
from train import read_episodes


class SmallRouter(BoundaryRouter):
    """Both output rules receive exactly the same 32-wide GRU and 16-wide enriched state."""
    def __init__(self):
        super().__init__()
        self.visual=nn.Linear(192,32);self.goal=nn.Linear(512,32);self.robot=nn.Linear(23,32)
        self.recurrent=nn.GRU(32,32,batch_first=True)
        self.enrich=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,16),nn.Tanh())


def prep(action,routers,split):
    meta=json.loads((action/'cache/manifest.json').read_text());data=read_episodes(action/'cache',meta['splits'][split],min_length=BLOCK);base,pol,dec,norm=setup(action);reference_histories(data,base,pol);common_costs(data,base,pol,dec,norm);add_visual(data,RawProjection(routers/'projections/metric.pt'));return data


def teacher(routers,mode,seed):
    file=routers/'models/metric'/f'{mode}_s{seed}.pt';ck=torch.load(file,map_location='cuda',weights_only=True);net=BoundaryRouter().cuda().eval();net.load_state_dict(ck['net']);return net,ck


@torch.inference_mode()
def labels(data,net,ck):
    logits,_,info=block_scores(net,ck['mode'],data,ck['language']);logits=logits-ck['threshold'];encoded={}
    for e in data:
        block=logits[torch.from_numpy(info[:,0]==e['id'])].cuda();assert len(block)==len(e['a'])//BLOCK;encoded[e['id']]=block
    return logits,info,encoded


def imitation_threshold(logit,reference,info):
    truth=choose(reference,0);rank=[];tasks=torch.from_numpy(info[:,1]);groups=tasks.unique()
    for th in np.r_[-20.,np.linspace(-6,6,121),20.]:
        cut=choose(logit,float(th));good=(cut==truth).float();distance=(cut-truth).abs().float();acc=float(torch.stack([good[tasks==g].mean() for g in groups]).mean());err=float(torch.stack([distance[tasks==g].mean() for g in groups]).mean());rank.append((-acc,err,abs(th),float(th)))
    value,err,_,th=min(rank);return th,dict(source_validation_exact=-value,source_validation_abs_ticks=err)


def objective(student_logits,teacher_logits):
    teacher_choice=choose(teacher_logits,0)-FIRST
    # The supervision is entire causal hazard traces plus the teacher's actual first accepted stop.
    soft=F.binary_cross_entropy_with_logits(student_logits,(teacher_logits/.75).sigmoid())
    hard=F.nll_loss(probabilities(student_logits).clamp_min(1e-8).log(),teacher_choice)
    return .5*soft+.5*hard


def run(action,routers,root,steps):
    root.mkdir(exist_ok=True);out=root/'models';out.mkdir(exist_ok=True);torch.set_float32_matmul_precision('highest');parent=json.loads((routers/'freeze.json').read_text());spec=dict(teacher_lock=checksum(routers/'freeze.json'),source='metric',visual_projection=parent['projection']['metric'],shared_motor=parent['shared_motor'],train_episode_manifest=checksum(action/'cache/manifest.json'),width=dict(teacher_gru=80,teacher_enriched=48,student_gru=32,student_enriched=16),teacher_and_student=['geometry','free'],seeds=[11,22,33],steps=steps,labels='Only source episodes for training; image metric, measured robot sensors, previous command and goal; hard second launch plus soft teacher hazard profile at legal phases5..14. All students share the same causal input and exact two-per-20 budget.',calibration='Choose one threshold on source-validation teacher exact split agreement, tie-break mean absolute phase discrepancy then |threshold|. Action-only student uses the existing source-validation motor criterion.',controls='Same-head distillation, unmodified other-head trained directly on action, matched small action-trained head, source majority clock, fixed10, marginal chance/expected chance, teacher nondeadline and per-class recall.',outcomes='All 4896 complete test blocks and all sustained frames on ten previously used held-out tasks. Compare exact agreement, marginal chance/Kappa, within-one tick, phase confusion, and normalized action error. This is an observational functional test; no physical native queue.')
    pp=root/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=spec:raise ValueError('Different distillation protocol')
    pp.write_text(json.dumps(spec,indent=2));train=prep(action,routers,'train');val=prep(action,routers,'validation');hashes={};clocks={}
    for seed in spec['seeds']:
        teachers={};targets={};validation={}
        for kind in ['geometry','free']:
            net,ck=teacher(routers,kind,seed);lang=ck['language'];train_l,_,targets[kind]=labels(train,net,ck);validation[kind],vid,_=labels(val,net,ck);classes=choose(train_l,0).numpy();freq=np.bincount(classes-FIRST,minlength=LAST-FIRST+1)/len(classes);clocks[f'{kind}_s{seed}']=dict(mode=int(freq.argmax())+FIRST,probs=freq.tolist());teachers[kind]=checksum(routers/'models/metric'/f'{kind}_s{seed}.pt')
        for aim in ['action','geometry','free']:
            for mode in ['geometry','free']:
                name=f'{aim}_to_{mode}_s{seed}';dest=out/f'{name}.pt'
                if not dest.exists():
                    torch.manual_seed(seed);student=SmallRouter().cuda();opt=torch.optim.AdamW(student.parameters(),lr=.00065,weight_decay=.004);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00007);rng=np.random.default_rng(seed+35259)
                    for step in range(1,steps+1):
                        es=[train[i] for i in rng.integers(len(train),size=20)];ss=np.array([BLOCK*int(rng.integers(len(e['a'])//BLOCK)) for e in es]);h=context(student,es,lang,ss+BLOCK);s=student.scores(h,mode);ix=torch.tensor(ss,device='cuda')[:,None]+torch.arange(BLOCK,device='cuda');logits=student.hazards(s[torch.arange(len(es),device='cuda')[:,None],ix]);
                        if aim=='action':
                            c=torch.stack([e['curve'][j//BLOCK] for e,j in zip(es,ss)]);loss,_,_=stopping_loss(logits,c)
                        else:
                            target=torch.stack([targets[aim][e['id']][j//BLOCK] for e,j in zip(es,ss)]);loss=objective(logits,target)
                        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1.);opt.step();sched.step()
                        if step%400==0:print(name,step,float(loss.detach()),flush=True)
                    v,c,info=block_scores(student.eval(),mode,val,lang);assert np.array_equal(info,vid)
                    if aim=='action':thr,cal=calibrate(v,c,info,mode)
                    else:thr,cal=imitation_threshold(v,validation[aim],info)
                    tmp=dest.with_suffix('.part');torch.save(dict(net=student.cpu().state_dict(),source='metric',mode=mode,aim=aim,seed=seed,threshold=thr,cal=cal,language=lang.cpu(),teacher=teachers.get(aim),teacher_parameters=sum(p.numel() for p in net.parameters()),parameters=sum(p.numel() for p in student.parameters())),tmp);tmp.replace(dest);dest.with_suffix('.json').write_text(json.dumps(dict(threshold=thr,cal=cal,sha256=checksum(dest)),indent=2))
                hashes[dest.name]=checksum(dest)
    (root/'source_clocks.json').write_text(json.dumps(clocks,indent=2));tmp=root/'freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),models=hashes,clock=checksum(root/'source_clocks.json'),plan=checksum(pp),teacher_freeze=checksum(routers/'freeze.json'),shared_motor=spec['shared_motor']),indent=2));tmp.replace(root/'freeze.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',type=Path);p.add_argument('routers',type=Path);p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();run(a.action,a.routers,a.root,a.steps)
