"""Register and deploy the supplementary boundary-credit test on sixteen unused starts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from cohorts import store
from lock import seal,sha
from analyze import read

NAMES=('credited','suppressed','fixed','previous_command')


def cohorts(root):
    path=root/'protocol/credit';path.mkdir(exist_ok=True,parents=True)
    trials=[dict(suite=s,task=t,init=i,split='test',task_exposure='heldout_instruction' if s=='10' else 'training_instruction')
            for i in (12,37) for s in ('spatial','object','goal','10') for t in (0,4)]
    store(path/'test.jsonl',trials)


def freeze(root,wrapper):
    scope=root/'protocol/credit';man=root/'cache/manifest.json'
    for name in NAMES:
        rel={'fixed':'models/fixed_s11','suppressed':'ablations/models/detached_s11'}.get(name,'models/geometry_s11')
        ck=root/(rel+'.pt');receipt=ck.with_suffix('.json')
        rec=json.loads(receipt.read_text())
        if rec['sha256']!=sha(ck) or rec['manifest_sha256']!=sha(man):raise ValueError('Boundary-training receipt mismatch')
        sources=[receipt,man,scope/'CREDIT.md']
        if name=='previous_command':sources.extend([root/'code/analytic_clock.py',root/'code'/wrapper])
        print(seal(SimpleNamespace(root=root,model='credit_'+name+'_s11',seed=11,kind='learned',schedule='fixed10' if name=='fixed' else 'quota40',
                        token='normal',weights=ck,source=sources,manifests=[scope/'test.jsonl'])),flush=True)


def deploy(root,port,parallel,wrapper):
    logs=root/'native/worker_d';logs.mkdir(exist_ok=True,parents=True)
    while not (logs/'test_inertia_geometry_s11_quota40_masked.complete').is_file():time.sleep(10)
    manifest=root/'protocol/credit/test.jsonl'
    env={**os.environ,'PYTHONPATH':f'{root}/code:/workspace/encoder:/workspace/sim','HF_HOME':str(root.parent/'hf'),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
    # Wrappers may import the legacy tokenizer before native AnchorAssets configures it.
    # Use the original checkpoint configuration before Python import in either path.
    cfg=json.loads((root.parent/'tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']
    env.update(USE_LANG=str(cfg['lang']),TASK_EMB=str(cfg['task_emb']),DEC_LAYERS=str(cfg['dec_layers']))
    for mode in NAMES:
        name='credit_'+mode+'_s11';lock=root/'protocol/locks'/(name+'.json')
        reg=json.loads(lock.read_text());file=wrapper if mode=='previous_command' else 'rollout.py'
        cmd=[sys.executable,'-u',str(root/'code'/file),'--manifest',str(manifest),'--kind','learned','--model',name,
             '--weights',reg['weights'],'--schedule',reg['schedule'],'--token','normal','--seed','11','--lock',str(lock),
             '--parallel',str(parallel),'--port',str(port),'--frame-stride','8']
        with (logs/f'{name}.log').open('a') as out:
            for _ in range(2):
                print(name,flush=True)
                if subprocess.run(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT).returncode==0:break
                time.sleep(3)
            else:raise RuntimeError('Native credit test failed: '+name)
        rows=[]
        for s in read(manifest):
            fn=f"{s['suite']}_t{s['task']:02d}_i{s['init']:02d}.json"
            r=json.loads((root/'native/test'/name/'rows'/fn).read_text())
            if r['weights_sha256']!=reg['weights_sha256']:raise ValueError('Incorrect follow-up weight')
            rows.append(r)
        (logs/f'{name}.complete').write_text(str(len(rows))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('cohorts','freeze','run'));p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'))
    p.add_argument('--wrapper',default='gripper_rollout.py');p.add_argument('--port',type=int,default=17320);p.add_argument('--parallel',type=int,default=4)
    a=p.parse_args()
    if a.stage=='cohorts':cohorts(a.root)
    elif a.stage=='freeze':freeze(a.root.absolute(),a.wrapper)
    else:deploy(a.root.absolute(),a.port,a.parallel,a.wrapper)
