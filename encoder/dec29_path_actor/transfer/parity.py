"""Repeat two immutable, unscored original native references on the expansion device."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
import importlib.util
base=Path('/workspace/aktok/dec29_path_actor');main=base/'transfer';parity=main/'parity';sys.path.insert(0,str(base/'code'))
spec=importlib.util.spec_from_file_location('transfer_native',main/'code/native.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
def run():
    while not Path('/workspace/dec28/sim_ready').exists():time.sleep(4)
    from native_anchor import AnchorAssets
    from sim_client import Sim
    from straight_runtime import VisualStream
    from study import frozen,image,words,dump,sha
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');assets=AnchorAssets();v=image();proj=VisualStream(None,base/'inputs/projections.npz','cuda');text=words()
    for p in ('test','receipts'):(parity/p).mkdir(exist_ok=True)
    native.R=parity
    sim=Sim(port=22498,server=str(main/'code/components_server.py'),log=str(parity/'sim.log'));rows=[]
    try:
        for p in sorted((parity/'original').glob('*.npz')):
            with np.load(p) as orig:
                suite=str(orig['suite']);task=int(orig['task']);init=int(orig['init']);seed=int(orig['seed'])
                sc=dict(suite=suite,task=task,init=init,instruction=str(orig['instruction']),data_id=assets.task_id(str(orig['instruction'])),family='unscored')
                ck=frozen(seed);native.trial(sim,assets,v,proj,text,None,[],sc,ck,None,0.,'parent','prior',seed,'clean','engineering-validation',22498)
                q=parity/'test'/f'{suite}_{task}_{init}_{seed}_clean_parent_prior.npz'
                with np.load(q) as new:
                    n=min(int(orig['steps']),int(new['steps']));u=np.max(abs(orig['action'][:n]-new['action'][:n]),1);d=np.flatnonzero(u>1e-6)
                    rows.append(dict(case=p.stem,pinned_reference=sha(p),same_physical_start=bool(orig['start']==new['start']),same_camera=bool(orig['camera']==new['camera']),
                        identical_actions=bool(np.array_equal(orig['action'],new['action'])),identical_measured_state=bool(np.array_equal(orig['q'],new['q'])),
                        success=[bool(orig['success']),bool(new['success'])],steps=[int(orig['steps']),int(new['steps'])],max_action_delta=float(u.max()),first_action_difference=int(d[0]) if len(d) else None))
    finally:sim.close()
    assert len(rows)==2;dump(parity/'report.json',dict(reference=rows,excluded_from_efficacy=2))
if __name__=='__main__':run()
