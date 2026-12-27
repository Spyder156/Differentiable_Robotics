"""Re-execute original controls on the worker hosting the new instruction panel."""
import argparse
import json
from pathlib import Path

import torch
from metric_native import Camera,MetricRunner
from metric_model import MetricMotor,scales
from native import test
from native_anchor import AnchorAssets
from sim_client import Sim
from straight_runtime import VisualStream


def run(root,base,server):
    expected=json.loads((root/'bridge_reference.json').read_text())
    asset=Camera(AnchorAssets(load_vision=False),'inertia');proj=VisualStream(None,base/'projections.npz',source='inertia')
    sim=Sim(port=21825,server=str(server),log=str(root/'bridge_sim.log'));out=root/'bridge';out.mkdir(exist_ok=True)
    results=[]
    try:
        for ref in expected:
            c={k:ref[k] for k in ('suite','task','init')};kind=ref['kind'];seed=ref['seed']
            ck=torch.load(root/'models'/f'inertia_{kind}_{seed}.pt',map_location='cuda',weights_only=True)
            net=MetricMotor(ck['lang_dim'],scales(base/'projections.npz','inertia')).cuda().eval();net.load_state_dict(ck['weights'])
            test(sim,c,out,'fixed',kind,seed,net,ck['stats'],asset,proj,MetricRunner)
            key='{suite}_t{task:02}_i{init:02}'.format(**c)+f'_{kind}_{seed}_fixed'
            observed=json.loads((out/(key+'.json')).read_text())
            checks={k:observed[k]==ref[k] for k in ('initial','camera','success','ticks','cut')}
            results.append(dict(key=key,checks=checks,original_success=ref['success'],new_success=observed['success'],original_ticks=ref['ticks'],new_ticks=observed['ticks']))
            if not checks['camera'] or not checks['initial']:raise ValueError(('Different initial simulator state',key))
    finally:sim.close()
    (root/'bridge.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('server',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root,a.base,a.server)
