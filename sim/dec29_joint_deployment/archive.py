"""Locate and independently hash the local files required to reproduce native inference."""
import argparse,json,shutil
from pathlib import Path
from protocol import save,sha

def run(repo,root):
    home=root.parent;spec=json.loads((root/'native_lock.json').read_text());runtime=root/'source/runtime';runtime.mkdir(parents=True,exist_ok=True)
    src=repo/'sim/dec29_joint_deployment';prior=repo/'sim/dec29_path_demo';train=home/'dec29_joint_pixels'
    for name,checksum in spec['code'].items():
        file=next(p for p in (src/name,prior/name,repo/'sim'/name,train/'code'/name) if p.is_file() and sha(p)==checksum)
        shutil.copyfile(file,runtime/name)
    visa=home/'dec29_workers/cache/vision/workspace/aktok'
    core=visa/'encoder_v1c/encoder_v1c_step6000.pt'
    assert sha(core)==spec['backbone']
    language=next(p for p in (train/'text_clip.npz',home/'dec28_policy/data/text_clip.npz',visa/'text_clip.npz') if p.is_file() and sha(p)==spec['language'])
    tasknames=home/'dec28_policy/data/tasks.json';assert sha(tasknames)==spec['instructions'];shutil.copyfile(tasknames,runtime/'tasks.json')
    for n,h in spec['trained'].items():assert sha(train/'models'/(n+'.pt'))==h
    save(root/'assets.json',dict(original_v1c=str(core),task_instruction_vectors=str(language),task_ids=str(runtime/'tasks.json'),weights=str(train/'models'),warmup_data=str(train/'shards'),backend_sources=str(runtime),tested_weights=len(spec['trained']),all_weights_verified=True,native_protocol=spec['protocol'],deployment_code=spec['code']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('root',type=Path);a=p.parse_args();run(a.repo,a.root)
