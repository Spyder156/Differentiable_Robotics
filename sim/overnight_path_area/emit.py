"""Generate nine 192-D emissions using nine separate causal observation windows."""
import hashlib,sys
from pathlib import Path
import numpy as np
import torch
from native import Camera,read_actor
from geometry import read,save,sha


def encode(source,parent):
    cam=Camera(parent/'inputs',parent/'original_camera.pt')
    with np.load(source) as f:
        rgb=f['rgb'];assert rgb.shape[1:]==(20,128,128,3)
        unique={};images=[];index=[]
        for clip in rgb:
            ids=[]
            for frame in clip:
                key=hashlib.sha256(frame.tobytes()).digest()
                if key not in unique:unique[key]=len(images);images.append(frame)
                ids.append(unique[key])
            index.append(ids)
        emb=np.concatenate([cam.encode(images[i:i+8]) for i in range(0,len(images),8)])
        lang=cam.language[[cam.ids[cam.clean(str(s))] for s in f['instruction']]].detach().cpu().numpy()
        return dict(z=emb[np.array(index)],q=f['q'],prev=f['prev'],ticks=f['ticks'],language=lang)


@torch.inference_mode()
def run(root,fresh=False):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.cuda.set_per_process_memory_fraction(.2)
    parent=root.parent/'token_recall';old=root.parent/'recovery_credit';rep=root.parent/'recovery_replication'
    if fresh:
        source=rep/'embedding.npz'
        assert (rep/'embedding_complete.json').exists() and (root/'fit_lock.json').exists()
        with np.load(source) as f:features={k:f[k] for k in ('z','q','prev','ticks','language')}
        rows=read(rep/'sensor_rows.json');part='fresh'; assert len(rows)==90
    else:
        source=old/'sensors.npz';features=encode(source,parent);rows=read(old/'rows.json');part='source'
        assert len(rows)==240 and sha(source)==read(old/'inputs.json')['sensors.npz']
    assert features['z'].shape==(len(rows),20,2304)
    for k in ('q','prev','ticks','language'):assert len(features[k])==len(rows)
    cam_digest=hashlib.sha256(features['z'].tobytes()).hexdigest()
    if not fresh:assert cam_digest==read(old/'camera_receipt.json')['embedding']
    gpu=[torch.as_tensor(features[k],device='cuda').to(torch.long if k=='ticks' else torch.float) for k in ('z','q','prev','ticks','language')]
    logs={};epochs={}
    for seed in (11,22,33):
        weight=parent/'models'/f'bidi_{seed}.pt';base=sha(weight)
        for kind in ('frozen','adapted'):
            actor=read_actor(weight).eval()
            if kind=='adapted':
                ck=old/'fits'/f'turn_adapted_{seed}.pt';delta=torch.load(ck,map_location='cpu',weights_only=True)['mixer']
                assert delta and not actor.load_state_dict(delta,strict=False).unexpected_keys
                mix=sha(ck)
            else:mix=base
            blocks=[]
            for offset in range(0,len(rows),16):
                x=gpu[:-1];lang=gpu[-1][offset:offset+16]
                # Group all nine windows per case without allowing later observations into earlier emissions.
                temporal=[torch.stack([a[offset:offset+16,s:s+12] for s in range(9)],1).flatten(0,1) for a in x]
                out=actor.mix(*temporal,lang.repeat_interleave(9,0))[:,-1].reshape(len(lang),9,192)
                blocks.append(out.float().cpu().numpy())
            key=f'{kind}_{seed}';epochs[key]=np.concatenate(blocks)
            logs[key]=dict(actor=base,mixer=mix,embeddings=hashlib.sha256(epochs[key].tobytes()).hexdigest())
    np.savez_compressed(root/(part+'_paths.npz'),**epochs)
    save(root/(part+'_emissions.json'),dict(ids=[r['id'] for r in rows],sensor=sha(source),camera=cam_digest,
          paths=sha(root/(part+'_paths.npz')),models=logs,observed_frames=20,windows=9,history=12))


if __name__=='__main__':run(Path(sys.argv[1]),len(sys.argv)>2 and sys.argv[2]=='fresh')
