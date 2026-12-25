"""Seal and run the optional four-arm held-out frame encoder transfer test."""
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

PAIRS=[(s,m) for s in ('relation','pca_anchor') for m in ('geometry','free')]


def cohorts(root):
    dst=root/'protocol/frame_transfer';dst.mkdir(parents=True,exist_ok=True)
    rows=[dict(suite=s,task=t,init=i,split='test',task_exposure='heldout_instruction' if s=='10' else 'training_instruction')
          for i in (7,24) for s in ('spatial','object','goal','10') for t in (0,4)]
    store(dst/'test.jsonl',rows)


def name(src,mode):
    return 'frame_'+src+'_'+mode+'_s11_quota40'


def freeze(root,study,frame_code,model_code):
    src=root/'code';scope=root/'protocol/frame_transfer';family=study/'fusion_models'
    full=json.loads((family/'freeze.json').read_text());manifest=root/'cache/manifest.json'
    if full['protocol']['source_manifest_sha256']!=sha(manifest):raise ValueError('Different controller training manifest')
    for source,mode in PAIRS:
        ck=family/source/f'{mode}_s11.pt';receipt=ck.with_suffix('.json')
        enc=study/('models/relation_s11.pt' if source=='relation' else 'pca.pt')
        if full['models'][source+'/'+ck.name]!=sha(ck) or json.loads(receipt.read_text())['sha256']!=sha(ck):raise ValueError(ck)
        if full['protocol']['encoder_hash' if source=='relation' else 'pca_hash']!=sha(enc):raise ValueError('Feature channel mismatch')
        assets=[scope/'FRAME_FUSION.md',src/'frame_feature_rollout.py',frame_code,model_code,enc,receipt,family/'freeze.json',manifest,src/'native_inertia.py']
        print(seal(SimpleNamespace(root=root,model=name(source,mode),seed=11,kind='learned',schedule='quota40',token='normal',
                                   weights=ck,source=assets,inertia=True,mask_inertia=False,manifests=[scope/'test.jsonl'])),flush=True)


def run(root,study,frame_code,model_code,port,parallel):
    logs=root/'native/worker_d';manifest=root/'protocol/frame_transfer/test.jsonl'
    while not (logs/'credit_previous_command_s11.complete').is_file():time.sleep(15)
    env={**os.environ,'PYTHONPATH':f'{model_code.parent}:{frame_code.parent}:{root}/code:/workspace/encoder:/workspace/sim',
         'HF_HOME':str(root.parent/'hf'),'HF_HUB_OFFLINE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    # Wrappers may import the legacy tokenizer before native AnchorAssets configures it.
    # Use the original checkpoint configuration before Python import in either path.
    cfg=json.loads((root.parent/'tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']
    env.update(USE_LANG=str(cfg['lang']),TASK_EMB=str(cfg['task_emb']),DEC_LAYERS=str(cfg['dec_layers']))
    for source,mode in PAIRS:
        key=name(source,mode);lock=root/'protocol/locks'/(key+'.json');reg=json.loads(lock.read_text())
        cmd=[sys.executable,'-P','-u',str(root/'code/frame_feature_rollout.py'),'--encoder-study',str(study),'--frame-source',source,'--inertia',
             '--manifest',str(manifest),'--kind','learned','--model',key,'--weights',reg['weights'],'--schedule','quota40','--token','normal',
             '--seed','11','--lock',str(lock),'--parallel',str(parallel),'--port',str(port),'--frame-stride','8']
        with (logs/(key+'.log')).open('a') as f:
            for _ in range(2):
                print(key,flush=True)
                if subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT).returncode==0:break
                time.sleep(3)
            else:raise RuntimeError(key)
        for r in read(manifest):
            uid=f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}.json"
            native=json.loads((root/'native/test'/key/'rows'/uid).read_text())
            if native['weights_sha256']!=reg['weights_sha256']:raise ValueError('Unexpected physical motor weights')
        (logs/(key+'.complete')).write_text('16\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('cohorts','freeze','run'));p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'))
    p.add_argument('--encoder-study',type=Path,default=Path('/workspace/aktok/inertia_relations'))
    p.add_argument('--frame-code',type=Path);p.add_argument('--model-code',type=Path);p.add_argument('--port',type=int,default=17320);p.add_argument('--parallel',type=int,default=4)
    a=p.parse_args()
    if a.stage=='cohorts':cohorts(a.root)
    elif a.stage=='freeze':freeze(a.root.absolute(),a.encoder_study.absolute(),a.frame_code.absolute(),a.model_code.absolute())
    else:run(a.root.absolute(),a.encoder_study.absolute(),a.frame_code.absolute(),a.model_code.absolute(),a.port,a.parallel)
