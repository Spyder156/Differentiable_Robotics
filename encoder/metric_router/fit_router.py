"""Train metric-only or PCA-only boundary vision with identical dense motor feedback."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from importlib.util import find_spec
import sys

# The visual and motor studies both have a train.py. The dense curve imports the motor trainer.
sys.path.insert(0, str(Path(find_spec("multichunk").origin).parent))
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from cost_curve import reference_histories
from dense_model import BLOCK,FIRST,LAST,stopping_loss
from dense_train import calibrate,checksum,common_costs,complete,setup
from metric_router import BoundaryRouter,RawProjection
from metric_train import MetricSource,TokenPCA
from prepare import DATA
from readouts import words
from train import read_episodes


def fold_projection(metric,source,path):
    # Compose all three frozen linear maps so live inference uses only one GEMM after DINO.
    c=torch.load(metric/'compression.pt',map_location='cpu',weights_only=True);W=torch.load(metric/'metric.pt',map_location='cpu',weights_only=True)['weights'][source].double();last=(c['axes'].double()/c['std'].double())@W;tok=c['tokens'];cls=tok['cls_basis'].double()/tok['cls_scale'].double();patch=tok['patch_basis'].double()/tok['patch_scale'].double();parts=[cls@last[:256]]+[patch@v for v in last[256:].split(128)];bias=-c['mean'].double()@last-tok['cls_mean'].double()@parts[0]-sum(tok['patch_mean'].double()@p for p in parts[1:]);torch.save(dict(matrix=torch.cat(parts).float(),bias=bias.float(),name=source,compression_sha256=checksum(metric/'compression.pt'),metric_sha256=checksum(metric/'metric.pt')),path)


def get_raw(e):
    with np.load(DATA/'frozen_feats'/e['file']) as f:return torch.tensor(np.concatenate((f['cls'],f['grid'].reshape(len(f['cls']),-1)),axis=1),device='cuda',dtype=torch.float32)


@torch.inference_mode()
def add_visual(data,projection):
    for e in data:e['visual']=projection(get_raw(e))


def context(net,es,lang,ends=None,mask=False):
    if ends is None:ends=[len(e['a']) for e in es]
    v,q,a=[pad_sequence([e[k][:s] for e,s in zip(es,ends)],batch_first=True) for k in ('visual','q','a')];prev=F.pad(a[:,:-1],(0,0,1,0));return net.trajectory(v,lang[[e['task'] for e in es]],q,prev,mask=mask)[0]


@torch.inference_mode()
def block_scores(net,mode,data,lang,mask=False):
    values=[];curves=[];info=[]
    for i in range(0,len(data),16):
        es=data[i:i+16];states=context(net,es,lang,mask=mask);score=net.scores(states,mode)
        for j,e in enumerate(es):
            K=len(e['a'])//BLOCK
            if K:
                values.append(net.hazards(score[j,:BLOCK*K].reshape(K,BLOCK)).cpu());curves.append(e['curve'].cpu());info.extend((e['id'],e['task'],k*BLOCK) for k in range(K))
    return torch.cat(values),torch.cat(curves),np.array(info)


def run(metric,action,out,steps):
    out.mkdir(exist_ok=True);models=out/'models';models.mkdir(exist_ok=True);proj=out/'projections';proj.mkdir(exist_ok=True);base,pol,dec,norm=setup(action);lang=words();meta=json.loads((action/'cache/manifest.json').read_text());seeds=[11,22,33];motor=action/'models/geometry_s11.pt';torch.set_float32_matmul_precision('highest');plan=dict(manifest=checksum(action/'cache/manifest.json'),metric_freeze=checksum(metric/'freeze.json'),shared_motor=checksum(motor),router_inputs='Exactly one 192D visual channel (learned metric OR matched PCA), frozen text instruction, measured robot state and preceding actual command. Original motor language Surface is isolated from the gate.',sources=['metric','pca192'],modes=['geometry','free'],seeds=seeds,updates=steps,batch=12,clock='Two launches per complete 20 ticks; second can start at any phase 5..15',supervision='Exact normalized expert command losses of all eleven candidate stopping times under same motor/planner/feedback. Gradients train the router; all motor, camera and goal-feature weights frozen.',placebo='Permute complete-block timing among held-out demonstrations within task; cyclically rotate fully sorted block list by a fixed half-length. This uses replay schedules as a retrospective placebo; no test outcomes determine permutation.',candidate_native='Reserved fresh router comparison.')
    plan['candidate_native']='Init 6/32 on tasks 0/4 in four suites, four seed11 arms on evaluation’s common device. The physical-event study previously used init 6 for a different assay.'
    pp=out/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:raise ValueError('Parent research plan changed')
    pp.write_text(json.dumps(plan,indent=2));pca=TokenPCA(metric/'compression.pt');train,val=[read_episodes(action/'cache',meta['splits'][s],min_length=20) for s in ('train','validation')]
    for group in [train,val]:reference_histories(group,base,pol);common_costs(group,base,pol,dec,norm)
    reports={};hashes={};ph={}
    for source in plan['sources']:
        path=proj/f'{source}.pt';fold_projection(metric,source,path);ph[source]=checksum(path);pj=RawProjection(path);x=get_raw(val[0]);multi=MetricSource(metric,source,pca).encode(x);err=float((pj(x)-multi).abs().max());assert err<.001,err;reports[source]=dict(multistage_max_abs=err);add_visual(train,pj);add_visual(val,pj)
        folder=models/source;folder.mkdir(exist_ok=True)
        for seed in seeds:
            for mode in plan['modes']:
                target=folder/f'{mode}_s{seed}.pt'
                if not target.exists():
                    torch.manual_seed(seed);net=BoundaryRouter().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.005);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006);rng=np.random.default_rng(seed+24113)
                    for step in range(1,steps+1):
                        es=[train[j] for j in rng.integers(len(train),size=12)];s=np.array([BLOCK*int(rng.integers(len(e['a'])//BLOCK)) for e in es]);h=context(net,es,lang,s+BLOCK);v=net.scores(h,mode);ix=torch.as_tensor(s,device='cuda')[:,None]+torch.arange(BLOCK,device='cuda');b=torch.arange(len(es),device='cuda')[:,None];values=net.hazards(v[b,ix]);curve=torch.stack([e['curve'][t//BLOCK] for e,t in zip(es,s)]);loss,expected,aux=stopping_loss(values,curve);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
                        if step%300==0:print(source,mode,seed,step,float(expected.detach()),float(aux.detach()),flush=True)
                    val_l,val_c,val_i=block_scores(net.eval(),mode,val,lang);thr,cal=calibrate(val_l,val_c,val_i,mode);tmp=target.with_suffix('.part');torch.save(dict(net=net.cpu().state_dict(),source=source,mode=mode,seed=seed,threshold=thr,cal=cal,language=lang.cpu(),shared_motor=plan['shared_motor'],projection_sha256=ph[source]),tmp);tmp.replace(target);target.with_suffix('.json').write_text(json.dumps(dict(threshold=thr,cal=cal,projection=ph[source],sha256=checksum(target)),indent=2))
                hashes[f'{source}/{target.name}']=checksum(target)
    (out/'projection_parity.json').write_text(json.dumps(reports,indent=2));tmp=out/'freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),models=hashes,projection=ph,shared_motor=plan['shared_motor'],plan=checksum(pp),runtime={n:checksum(Path(__file__).with_name(n)) for n in ['metric_router.py','fit_router.py']}),indent=2));tmp.replace(out/'freeze.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metric',type=Path);p.add_argument('action',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=900);a=p.parse_args();run(a.metric,a.action,a.out,a.steps)
