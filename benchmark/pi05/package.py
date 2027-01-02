"""Seal an executable motor+noise-law reference; native and native_return share stock weights."""
import argparse
from pathlib import Path
import json

from pilot_data import digest,write


def publish(root, arm, rung, law_sha=None, source_sha=None):
    motor='turn' if arm=='geometry_return' else 'stock'
    base=Path('outputs')/motor/f'step{rung:06d}'
    record=json.loads((root/base/'receipt.json').read_text())
    assert record['updates']==rung and record['seed']==11 and record['full_random'] and not record['any_pretrained_weights']
    assert record['source_manifest_sha']==digest(root/'registry/episodes.json')
    folder=root/'outputs'/arm/f'step{rung:06d}';folder.mkdir(parents=True,exist_ok=True)
    if arm!='native':assert (folder/'law.npz').is_file() and law_sha and source_sha
    supervised_cost=[];return_cost=[]
    for k in (128,512,2048):
        if k>rung:continue
        lease=root/'outputs'/motor/f'lease_{k:06d}.json'
        if lease.exists():supervised_cost.append(json.loads(lease.read_text())['exclusive_device_wall_seconds'])
        source=root/'return_evidence'/arm/f'step{k:06d}'/'verified.json'
        if arm!='native' and source.exists():return_cost.append(json.loads(source.read_text())['exclusive_device_wall_seconds'])
    out=dict(family='pi05',arm=arm,seed=11,step=rung,base=str(base),base_receipt_sha256=digest(root/base/'receipt.json'),
             initial_shared_trunk_sha=record['trunk_init_sha'],parameters=record['parameters'],
             source_draw_sha=record['draw_digest'],supervised_gpu_seconds=record['train_gpu_seconds'],
             source_windows=record['actual_origin_and_arrival_examples'],law_sha256=law_sha,source_return_receipt_sha256=source_sha,
             law_file_sha256=digest(folder/'law.npz') if arm!='native' else None,
             measured_supervised_device_lease_seconds=sum(supervised_cost),measured_return_device_lease_seconds=sum(return_cost),
             training_device_hours=(sum(supervised_cost)+sum(return_cost))/3600,
             source_norm_sha=record['source_norm_sha'],real_flow_noise_time_sha=record['real_flow_noise_time_digest'],
             source_tensor_sha=record['source_tensor_digest'],
             deployed_code_sha256={str(p.relative_to(root)):digest(p) for p in
                  [root/'code/bench/benchmark_runtime.py',root/'code/bench/return_law.py',root/'code/bench/fast_restore.py',
                   root/'code/actor/full_model.py',root/'code/actor/pilot_data.py']},
             registration=digest(root/'registry/registration.json'),protocol=digest(root/'code/bench/protocol.json'))
    if (folder/'receipt.json').exists():assert json.loads((folder/'receipt.json').read_text())==out
    else:write(folder/'receipt.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rung',type=int);p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'))
    a=p.parse_args();publish(a.root,'native',a.rung)
