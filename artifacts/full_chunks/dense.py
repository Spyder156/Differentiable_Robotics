"""Register, run and audit the prospective split-only native experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from analyze import read,analyze
from cohorts import store
from lock import seal,sha
from supervise import SEEDS

MODES={'geometry':SEEDS,'free':SEEDS,'fixed':(11,)}


def name(mode,seed):
    return f'dense_{mode}_s{seed}_two20'


def cohorts(root):
    folder=root/'protocol/dense';folder.mkdir(exist_ok=True,parents=True)
    rows=[dict(suite=s,task=t,init=i,split='test',task_exposure='heldout_instruction' if s=='10' else 'training_instruction')
          for i in (16,41) for s in ('spatial','object','goal','10') for t in (0,4)]
    store(folder/'test.jsonl',rows)


def freeze(root,study):
    freeze_file=study/'models/isolation/freeze.json';f=json.loads(freeze_file.read_text())
    motor=root/'models/geometry_s11.pt';src=study/'code';protocol=root/'protocol/dense';plan=study/'plan.json'
    base_assets=[motor,root/'code/dense_rollout.py',freeze_file,plan,protocol/'DENSE.md',root/'cache/manifest.json']
    if (sha(motor),sha(plan))!=(f['shared_motor'],f['plan']):raise ValueError('Motor or training plan changed')
    if json.loads(plan.read_text())['manifest']!=sha(root/'cache/manifest.json'):raise ValueError('Different imitation splits')
    for k,h in f['source'].items():
        if sha(src/k)!=h:raise ValueError('Training/inference source changed '+k)
        base_assets.append(src/k)
    for mode,seeds in MODES.items():
        for seed in seeds:
            ck=study/'models/isolation'/f'{mode}_s{seed}.pt';receipt=ck.with_suffix('.json')
            if f['models'][ck.name]!=sha(ck) or json.loads(receipt.read_text())['sha256']!=sha(ck):raise ValueError(ck)
            print(seal(SimpleNamespace(root=root,model=name(mode,seed),seed=seed,kind='learned',schedule='quota40',token='normal',
                weights=ck,source=[*base_assets,receipt],manifests=[protocol/'test.jsonl'])),flush=True)


def execute(root,study,port,parallel):
    logs=root/'native/worker_d';manifest=root/'protocol/dense/test.jsonl'
    while not (logs/'frame_pca_anchor_free_s11_quota40.complete').is_file():time.sleep(12)
    env={**os.environ,'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),
         'HF_HUB_OFFLINE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    # Wrappers may import the legacy tokenizer before native AnchorAssets configures it.
    # Use the original checkpoint configuration before Python import in either path.
    cfg=json.loads((root.parent/'tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']
    env.update(USE_LANG=str(cfg['lang']),TASK_EMB=str(cfg['task_emb']),DEC_LAYERS=str(cfg['dec_layers']))
    for seed in SEEDS:
        for mode,seeds in MODES.items():
            if seed not in seeds:continue
            key=name(mode,seed);lock=root/'protocol/locks'/(key+'.json');reg=json.loads(lock.read_text())
            cmd=[sys.executable,'-u',str(root/'code/dense_rollout.py'),'--dense-runtime',str(study/'code/dense_runtime.py'),
                 '--motor-weights',str(root/'models/geometry_s11.pt'),'--manifest',str(manifest),'--kind','learned','--model',key,
                 '--weights',reg['weights'],'--schedule','quota40','--token','normal','--seed',str(seed),'--lock',str(lock),
                 '--parallel',str(parallel),'--port',str(port),'--frame-stride','8']
            with (logs/(key+'.log')).open('a') as out:
                for _ in range(2):
                    if subprocess.run(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT).returncode==0:break
                else:raise RuntimeError(key)
            (logs/(key+'.complete')).write_text('16\n')


def publish(root):
    from evidence import report
    from monitor import write
    manifest=root/'protocol/dense/test.jsonl';out=root/'analysis/dense'
    if not manifest.is_file():return False
    arms={mode:{str(s):name(mode,s) for s in seeds} for mode,seeds in MODES.items()}
    units=[f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json" for r in read(manifest)]
    counts={n:sum((root/'native/test'/n/'rows'/u).is_file() for u in units) for v in arms.values() for n in v.values()}
    write(out/'coverage.json',dict(recorded=counts,required=len(units)))
    if min(counts.values())<len(units):return False
    if not (out/'outcomes.json').is_file():
        for mode,deps in arms.items():
            for n in deps.values():
                for u in units:
                    v=json.loads((root/'native/test'/n/'rows'/u).read_text());cuts=v['cut_steps']
                    for t in range(0,v['steps'],20):
                        phases=[c-t for c in cuts if t<=c<t+20]
                        if phases[0]!=0 or len(phases)>2 or (v['steps']>=t+20 and len(phases)!=2):raise ValueError((n,u,t,phases))
                        if len(phases)==2 and not (5<=phases[1]<=15):raise ValueError((n,u,t,phases))
                        if mode=='fixed' and phases!=[p for p in (0,10) if t+p<v['steps']]:raise ValueError('Wrong fixed condition')
        plan=out/'comparison.json';write(plan,dict(arms=arms,single_physical_checkpoint=['fixed'],comparisons={
            'geometry_minus_fixed':['geometry','fixed'],'free_minus_fixed':['free','fixed'],'geometry_minus_free':['geometry','free']}))
        analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=out/'outcomes.json',verify_traces=True))
    if not (out/'native-rollouts.html').is_file():
        report(SimpleNamespace(root=root,manifest=manifest,out=out,first=name('geometry',11),second=name('fixed',11)))
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['cohorts','freeze','run','report'])
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--study',type=Path,default=Path('/workspace/aktok/dense_cut'))
    p.add_argument('--port',type=int,default=17280);p.add_argument('--parallel',type=int,default=4)
    a=p.parse_args();r=a.root.absolute()
    if a.stage=='cohorts':cohorts(r)
    elif a.stage=='freeze':freeze(r,a.study.absolute())
    elif a.stage=='run':execute(r,a.study.absolute(),a.port,a.parallel)
    else:
        while not publish(r):time.sleep(90)
