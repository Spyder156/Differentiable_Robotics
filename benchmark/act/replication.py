"""Conditional seed-22 source and final held experiment, isolated from primary artifacts."""
import json,os,time
from pathlib import Path
import cv2,torch
from fit import R,ARMS,SEED,Bank,train,dump,sha
from physical import init_pool
from engine import read,source,held
import engine
BASE=Path('/workspace/standard_act')
def main():
    assert SEED==22 and R==BASE/'followup/seed22'
    cv2.setNumThreads(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    for dir in ('runs','logs','models','profiles','return','cursors'):(R/dir).mkdir(parents=True,exist_ok=True)
    for name in ('data','source','stats.json','registry','cfg','drain'):
        if not (R/name).is_symlink():(R/name).symlink_to(BASE/name)
    (R/'code').mkdir(exist_ok=True)
    if not (R/'code/native_server.py').exists():(R/'code/native_server.py').symlink_to(BASE/'code/native_server.py')
    stages=read(BASE/'profiles/budgets.json')['checkpoints'];goals=read(R/'stats.json')['goals']
    src=read(R/'registry/source_starts.json')['cases'];test=read(R/'registry/held.json')['cases']
    bank=Bank(R);engine._val_bank=bank
    for j,step in enumerate(stages):
        for arm in ARMS:
            if (BASE/'drain').exists():raise SystemExit('scoped drain')
            if not (R/'models'/f'{arm}_{step}_bc.json').exists():
                train(bank,arm,step,8)
        pool,engines=init_pool(8,base_port=33840,evidence_root=R)
        try:
            cases=[x for x in src if x['layout']==(3,13,23)[j]];assert len(cases)==40
            source(step,j,cases,engines,pool,goals)
            if j==2:
                paths={arm:sha(R/'models'/f'{arm}_{step}.pt') for arm in ARMS}
                dump(R/'weights_lock.json',dict(models=paths,source_only=True,registry=sha(R/'registry/held.json')))
                held(step,j,test,engines,pool,goals)
        finally:
            list(pool.map(lambda s:s.close(),engines));pool.shutdown()
    dump(R/'native_complete.json',dict(source=360,held=240))
if __name__=='__main__':main()
