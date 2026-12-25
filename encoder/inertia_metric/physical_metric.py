"""Compare frozen nuisance metrics on the earlier physical assay and a reserved new cohort."""
import argparse
from datetime import datetime,timezone
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from grasp_state import Features
from physical_events import resize
from physical_score import ARMS,classifier,feature_scene,assess
from prepare import DATA
from readouts import Source
from sim_client import Sim
from state_train import file_hash
from metric_train import MetricSource,NAMES,TokenPCA


def fresh_scenes(state_root, destination):
    spec=json.loads((state_root/'physical/plan.json').read_text());out=destination/'episodes';out.mkdir(exist_ok=True,parents=True)
    server=state_root/'code/sim_server.py';sim=Sim(port=17730,server=str(server),log=str(destination/'server.log'))
    try:
        for suite,task,init in product(spec['suites'],[2,6],[9,35]):
            name=f'fresh_{suite}_{task}_{init}';file=out/f'{name}.npz'
            if file.exists():continue
            reference=None;payload={}
            for arm in ['hold','close','translate']:
                first=sim.fresh_reset(suite,task,init);initial=sim.fingerprint();history=[resize(first['img'])];proprio=[first['state']]
                for _ in range(spec['prefix_hold_steps']):
                    r=sim.step(spec['action']['hold']);history.append(resize(r['img']));proprio.append(r['state'])
                fingerprint=sim.fingerprint();history=np.stack(history);proprio=np.stack(proprio)
                if reference is None:
                    reference=(initial,fingerprint,history,proprio);payload.update(initial_fingerprint=initial,fork_fingerprint=fingerprint,history=history,history_q=proprio)
                if initial!=reference[0] or fingerprint!=reference[1] or not np.array_equal(reference[2],history) or not np.array_equal(reference[3],proprio):raise RuntimeError(f'Fresh fork mismatch in {name}/{arm}')
                rgb=[];states=[]
                for j in range(spec['branch_steps']):
                    r=sim.step(spec['action'][arm]);rgb.append(resize(r['img']));states.append(r['state'])
                payload[arm]=np.stack(rgb);payload[arm+'_q']=np.stack(states)
            tmp=file.with_suffix('.part')
            with tmp.open('wb') as f:np.savez_compressed(f,**payload)
            tmp.replace(file);print('collected',name,flush=True)
    finally:sim.close()
    return {p.name:file_hash(p) for p in sorted(out.glob('*.npz'))}


def process(inputs,files,split,previous,projector,models,sources):
    entries=[]
    for name,expected in sorted(files.items()):
        if not name.startswith(split+'_'):continue
        path=inputs/name
        if file_hash(path)!=expected:raise ValueError(name)
        rows,physical=feature_scene(path,previous,projector,models,sources);_,suite,task,init=path.stem.split('_');entries.append(dict(key=path.stem,task=f'{suite}_{task}',physical=physical,rows=rows));print('scored',name,flush=True)
    if len(entries)!=16:raise ValueError(f'Expected 16 {split} scenes, observed {len(entries)}')
    return entries


def summarize(report):
    scenes=report['scenes'];task=np.array([r['task'] for r in scenes]);truth=np.array([0,1,2,0,0,0,0]);groups={k:[k] for k in report['methods'] if not k.startswith('rotated')};groups['rotated_noise']=['rotated11','rotated22','rotated33'];table={};by={}
    for key,names in groups.items():
        ratios=np.mean([np.array([r['methods'][n]['ratio'] for r in scenes]) for n in names],axis=0);class_ok=np.mean([np.array([r['methods'][n]['class_pred'] for r in scenes])==truth for n in names],axis=0);recall=np.stack([class_ok[:,truth==i].mean(1) for i in range(3)],axis=-1);table[key]=dict(ratio=np.median(ratios,axis=0).tolist(),balanced=float(recall.mean()),recall=recall.mean(0).tolist(),larger=(ratios>1).mean(0).tolist());by[key]=np.stack([np.r_[np.median(ratios[task==t,:,2],axis=0),recall[task==t].mean()] for t in sorted(set(task))])
    diff={}
    for name in table.keys()-{'metric'}:
        d=by['metric']-by[name];rng=np.random.default_rng(7321);bs=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);diff[name]=dict(measures=['jaw_to_shift_at8','arm_to_shift_at8','balanced_accuracy'],paired_task=d.mean(0).tolist(),cluster95=np.percentile(bs,[2.5,97.5],axis=0).T.tolist())
    return dict(scenes=len(scenes),task_clusters=len(set(task)),table=table,metric_minus=diff)


def run(previous,state,root):
    out=root/'physical';out.mkdir(exist_ok=True);pca=TokenPCA(root/'compression.pt');sources={k:MetricSource(root,k,pca) for k in NAMES};sources.update({k:Source(previous,k) for k in ['raw_dino','inertia_v1c','ema_dino']});models={'raw':Features().cuda().eval(),'inertia':Features(DATA/'encoder_v1c/encoder_v1c_step6000.pt').cuda().eval()};old=state/'physical';files=json.loads((old/'complete.json').read_text())['files'];tools={};torch.set_float32_matmul_precision('high')
    plan=dict(old='Previously inspected native tasks 0/4 in four suites; sixteen calibration, sixteen separate evaluation starts. Standard paired study and ridge=0.1 classifier.',fresh='Exactly 16 further scene/init pairs, task indices 2/6 in spatial, object, goal,10; init IDs 9/35; same per-fork prehistory, motor interventions and true image translations, old classifier weights frozen. No further model or decoder calibration.',trigger='Run the fresh cohort when either held-out old-set jaw OR arm signal-to-1px ratio improves by >=10% over matched-width PCA, and the full semantic probe on the prior 48 histories correctly identifies at least 46 cases. Test no conditional claim about task success.',metrics=['jaw/one pixel at step8','EE translation/one pixel at step8','3-class balanced event decoding']);(out/'plan.json').write_text(json.dumps(plan,indent=2))
    calibration=process(old/'episodes',files,'calibration',previous,pca,models,sources)
    for name in sources:
        tools[name]=classifier([e['rows'][name] for e in calibration]);np.savez_compressed(out/f'{name}.npz',mean=tools[name][0],weight=tools[name][1])
    (out/'readout_lock.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),plan=file_hash(out/'plan.json'),calibration={k:file_hash(out/f'{k}.npz') for k in sources}),indent=2));entries=process(old/'episodes',files,'test',previous,pca,models,sources);report=assess(entries,tools,'previously inspected test');(out/'exploratory.json').write_text(json.dumps(report));result=summarize(report);(out/'exploratory_summary.json').write_text(json.dumps(result,indent=2));ratios=np.array(result['table']['metric']['ratio'])[:,-1]/np.array(result['table']['pca192']['ratio'])[:,-1];identity=json.loads((root/'results/metric.json').read_text())['identity']['full']['correct'];go=bool(max(ratios)>=1.1 and identity>=46);(out/'trigger.json').write_text(json.dumps(dict(run_fresh=go,ratios_relative_to_pca=ratios.tolist(),identities_correct=identity),indent=2));print('trigger',go,ratios,identity,flush=True)
    if go:
        fresh=out/'fresh';fresh.mkdir(exist_ok=True);files=fresh_scenes(state,fresh);(fresh/'complete.json').write_text(json.dumps(files,indent=2));entries=process(fresh/'episodes',files,'fresh',previous,pca,models,sources);report=assess(entries,tools,'fresh task indices and native starts');(fresh/'report.json').write_text(json.dumps(report));(fresh/'summary.json').write_text(json.dumps(summarize(report),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('state',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.previous,a.state,a.root)
