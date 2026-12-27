"""Source-only streaming checks for all queued controllers, including hidden test-sensor isolation."""
import argparse,json
from pathlib import Path
import numpy as np
from adaptive_native import Conditional,ALL
from pose_native import PoseController,ARMS
from motion_pose import pixels,flow_vector
from protocol import save


def main(h):
    study=h/'dec28_servo';cf=h/'dec28_straight/counterfactual';r=json.loads((cf/'protocol.json').read_text())['rows'][0]
    assert r['split']=='train'
    with np.load(cf/'features'/(r['key']+'.npz')) as f:z=np.concatenate([f['hist'][-1:],f['future'][2],f['future'][3,:1]]).reshape(4,-1).astype('f');end=f['future'][4,-1].flatten().astype('f')
    with np.load(cf/'scenes'/(r['key']+'.npz')) as f:im=np.concatenate([f['history'][-1:],f['rgb'][2],f['rgb'][3,:1]]);target=f['rgb'][4,-1]
    goal={'raw':end,'camera96':pixels(target)};sensors=[{'raw':a,'camera96':pixels(b)} for a,b in zip(z,im)]
    out={}
    for name,model,arms in [('adaptive',Conditional(study/'adaptive'),ALL),('supervised',PoseController(study/'supervised_pose'),ARMS)]:
        out[name]={}
        for a in arms:
            if a in ('hold','oracle'):continue
            commands=[]
            for i,obs in enumerate(sensors):
                selected=model.select(a,obs,goal,4-i,commands[-1] if commands else -1);commands.append(int(selected[0]));assert 0<=commands[-1]<7
            out[name][a]=commands
    assert out['adaptive']['local_online']==out['adaptive']['local_static'] and out['adaptive']['global_online']==out['adaptive']['global_static']
    assert all(out['adaptive'][a][0]==out['adaptive']['local_static'][0] for a in ('local_online_half','local_conditional','local_permuted_conditional'))
    a,b=sensors[0]['camera96'][None],goal['camera96'][None];odd=float(np.max(np.abs(flow_vector(a,b)+flow_vector(b,a))));assert odd<1e-5
    save(study/'source_stream_shape.json',dict(source=r['key'],commands=out,max_flow_swap_antisymmetry_error=odd,only_received=['raw camera code','exterior RGB pixels','previous issued primitive','remaining steps'],uses_proprio_at_execution=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);a=p.parse_args();main(a.hdd)
