"""Record full native branch photo sequences for the eight preassigned representation examples."""
import argparse,json,sys,types
from pathlib import Path
import numpy as np
import collect

def run(plan):
    sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
    import generate
    original=generate.branch;emit=collect.emit;frames=[]
    def branch(*args,**kwargs):
        success,images,n=original(*args,**kwargs);frames.append(images.copy());return success,images,n
    def packet(key,kind,**data):
        if kind=='observations':return
        emit(key,'witness',rgb=np.stack(frames),pay=data['pay'],native_hashes=data['native_hashes'],steps=data['steps'])
        frames.clear()
    generate.branch=branch;collect.emit=packet
    cases=json.loads(plan.read_text())['cases']
    subset=[c for tag in ('source_scene','new_task') for c in [v for v in cases if v['family']==tag][:4]]
    p=plan.with_name('witness_plan.json');p.write_text(json.dumps(dict(cases=subset)))
    collect.collect(types.SimpleNamespace(file=p,skip=''))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);run(p.parse_args().plan)

