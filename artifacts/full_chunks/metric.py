"""Register the source-only visual timing comparison."""
import argparse
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from analyze import read,analyze
from lock import seal,sha
from pathlib import Path
from cohorts import store

PAIRS=[(src,mode) for src in ('metric','pca192') for mode in ('geometry','free')]


def cohorts(root):
    folder=root/'protocol/metric';folder.mkdir(exist_ok=True,parents=True)
    rows=[dict(suite=s,task=t,init=i,split='test',task_exposure='heldout_instruction' if s=='10' else 'training_instruction')
          for i in (6,32) for s in ('spatial','object','goal','10') for t in (0,4)]
    store(folder/'test.jsonl',rows)


def name(source,mode):
    return f'visualmetric_{source}_{mode}_s11_two20'


def freeze(root,study,dense):
    reg=study/'freeze.json';f=json.loads(reg.read_text());scope=root/'protocol/metric'
    plan=study/'plan.json';cfg=json.loads(plan.read_text());motor=root/'models/geometry_s11.pt';manifest=root/'cache/manifest.json';runtime=study/'code'
    if (sha(plan),sha(motor),sha(manifest))!=(f['plan'],f['shared_motor'],cfg['manifest']):raise ValueError('Different source training data, motor or controller plan')
    assets=[scope/'METRIC.md',plan,reg,motor,manifest,dense/'code/dense_model.py',root/'code/dense_rollout.py',root/'code/metric_rollout.py']
    for key,digest in f['runtime'].items():
        if sha(runtime/key)!=digest:raise ValueError('Training or inference source drift')
        assets.append(runtime/key)
    for source,mode in PAIRS:
        weights=study/'models'/source/f'{mode}_s11.pt';receipt=weights.with_suffix('.json');r=json.loads(receipt.read_text());proj=study/'projections'/(source+'.pt')
        if f['models'][source+'/'+weights.name]!=sha(weights) or r['sha256']!=sha(weights):raise ValueError('Unexpected router checkpoint')
        if f['projection'][source]!=sha(proj) or r['projection']!=sha(proj):raise ValueError('Unexpected source projection')
        print(seal(SimpleNamespace(root=root,model=name(source,mode),seed=11,kind='learned',schedule='quota40',token='normal',
            weights=weights,source=[*assets,receipt,proj],manifests=[scope/'test.jsonl'])),flush=True)


def execute(root,study,dense,port,parallel):
    logs=root/'native/worker_d';manifest=root/'protocol/metric/test.jsonl'
    while not (logs/'dense_free_s33_two20.complete').is_file():time.sleep(10)
    env={**os.environ,'PYTHONPATH':f'{dense}/code:{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),
        'HF_HUB_OFFLINE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    # Wrappers may import the legacy tokenizer before native AnchorAssets configures it.
    # Use the original checkpoint configuration before Python import in either path.
    cfg=json.loads((root.parent/'tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']
    env.update(USE_LANG=str(cfg['lang']),TASK_EMB=str(cfg['task_emb']),DEC_LAYERS=str(cfg['dec_layers']))
    for source,mode in PAIRS:
        key=name(source,mode);lock=root/'protocol/locks'/(key+'.json');reg=json.loads(lock.read_text())
        args=[sys.executable,'-u',str(root/'code/metric_rollout.py'),'--metric-runtime',str(study/'code/metric_router.py'),'--motor-weights',str(root/'models/geometry_s11.pt'),
              '--projection-weights',str(study/'projections'/(source+'.pt')),'--manifest',str(manifest),'--kind','learned','--model',key,'--weights',reg['weights'],
              '--schedule','quota40','--token','normal','--seed','11','--lock',str(lock),'--parallel',str(parallel),'--port',str(port),'--frame-stride','8']
        with (logs/(key+'.log')).open('a') as out:
            for _ in range(2):
                if subprocess.run(args,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT).returncode==0:break
            else:raise RuntimeError(key)
        (logs/(key+'.complete')).write_text('16\n')


def publish(root):
    from monitor import write
    from evidence import report
    manifest=root/'protocol/metric/test.jsonl';out=root/'analysis/metric'
    if not manifest.is_file():return False
    arms={s+'_'+m:{'11':name(s,m)} for s,m in PAIRS}
    ids=[f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json" for r in read(manifest)]
    counts={ds['11']:sum((root/'native/test'/ds['11']/'rows'/uid).is_file() for uid in ids) for ds in arms.values()}
    write(out/'coverage.json',dict(recorded=counts,required_per_arm=len(ids)))
    if min(counts.values())!=len(ids):return False
    if not (out/'outcomes.json').is_file():
        for model in counts:
            for uid in ids:
                r=json.loads((root/'native/test'/model/'rows'/uid).read_text())
                for t in range(0,r['steps'],20):
                    phase=[c-t for c in r['cut_steps'] if t<=c<t+20]
                    if phase[0]!=0 or len(phase)>2 or (r['steps']>=t+20 and len(phase)!=2) or (len(phase)==2 and not 5<=phase[1]<=15):raise ValueError('Invalid dense timing')
        compare=out/'comparison.json'
        write(compare,dict(arms=arms,comparisons={'metric_geometry_minus_pca192_geometry':['metric_geometry','pca192_geometry'],
          'metric_free_minus_pca192_free':['metric_free','pca192_free'],'metric_geometry_minus_metric_free':['metric_geometry','metric_free'],
          'pca192_geometry_minus_pca192_free':['pca192_geometry','pca192_free']}))
        analyze(SimpleNamespace(root=root,manifest=manifest,plan=compare,out=out/'outcomes.json',verify_traces=True))
    if not (out/'native-rollouts.html').exists():
        report(SimpleNamespace(root=root,manifest=manifest,out=out,first=name('metric','geometry'),second=name('pca192','geometry')))
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',nargs='?',default='cohorts',choices=('cohorts','freeze','run','report'))
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));p.add_argument('--study',type=Path,default=Path('/workspace/aktok/metric_router'))
    p.add_argument('--dense',type=Path,default=Path('/workspace/aktok/dense_cut'));p.add_argument('--port',type=int,default=17280);p.add_argument('--parallel',type=int,default=4)
    a=p.parse_args();root=a.root.absolute()
    if a.stage=='cohorts':cohorts(root)
    elif a.stage=='freeze':freeze(root,a.study,a.dense)
    elif a.stage=='run':execute(root,a.study,a.dense,a.port,a.parallel)
    else:
        while not publish(root):time.sleep(90)
