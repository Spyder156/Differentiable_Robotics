"""Check every saved camera+motor pair before native comparisons are opened."""
import argparse,json,time
from pathlib import Path
import torch
from deployment import Camera,audit
from protocol import sha,save

@torch.inference_mode()
def run(root,out):
    config=json.loads((out/'native_protocol.json').read_text());cam=Camera(root,out/'tasks.json');weights={}
    for phase in config['phases']:
        for kind in config['kinds']:
            for seed in config['seeds']:
                name=f'{phase}_{kind}_{seed}'
                while not (root/'models'/(name+'.json')).exists():time.sleep(5)
                audit(root,out,name,cam,cam.attach(root,name))
                weights[name]=sha(root/'models'/(name+'.pt'))
    dependency={k:sha(out/'code'/k) for k in ('deployment.py','native.py','sim_server.py','sim_client.py','protocol.py','seal.py')}
    dependency.update({k:sha(root/'code'/k) for k in ('joint.py','study.py','grasp_state.py','dinov2_base_config.json')})
    save(out/'native_lock.json',dict(protocol=sha(out/'native_protocol.json'),code=dependency,trained=weights,backbone=sha(root/'encoder_v1c_step6000.pt'),language=sha(root/'text_clip.npz'),instructions=sha(out/'tasks.json'),
        parity={p.stem:sha(p) for p in sorted((out/'parity').glob('*.json'))},cudnn_motor_tf32=False,observed_source_windows=3,observed_excluded_windows=2))
    print('All 18 causal motor and source camera parities verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root,a.out)
